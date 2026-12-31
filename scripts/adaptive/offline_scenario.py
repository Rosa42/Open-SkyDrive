"""Deterministic offline end-to-end scenario for the adaptive experiment.

The scenario simulates a trusted multi-app task without real windows:
open Notepad, write three notes, search a controlled local loopback page,
capture its first result, append the source line, save a temporary TXT, and
reopen that file from disk. Only the local HTTP fixture and temporary files
are used; the model sees capabilities and decides through the Runtime.
"""

from dataclasses import replace
from html import escape
from html.parser import HTMLParser
from http.client import HTTPConnection, HTTPException
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import socketserver
from threading import Thread
from time import monotonic
from urllib.parse import parse_qs, quote, urlparse

from .contracts import ActionReceipt
from .fixture import Control, FixtureAdapter, Observation, Operation

SCENARIO_TARGET = "offline-scenario"
CAPABILITY_ORDER = (
    "open_notepad",
    "write_notes",
    "search_page",
    "capture_result",
    "append_source",
    "save_text",
    "reopen_verify",
)
SCENARIO_CAPABILITIES = dict.fromkeys(CAPABILITY_ORDER, "readback")
SCENARIO_OUTCOMES = frozenset({"archived"})

DEFAULT_QUERY = "城市垃圾分类 投放要点"
DEFAULT_TITLE = "城市垃圾分类投放要点（离线受控页）"
DEFAULT_RESULT_URL = "https://example.invalid/offline/garbage-sorting"
DEFAULT_NOTES = "一、厨余垃圾沥干投放。\n二、可回收物分类收集。\n三、有害垃圾单独投放。"


def _render_search_page(query, title, result_url):
    return (
        "<!doctype html><html lang='zh-CN'><head><meta charset='utf-8'>"
        f"<title>离线受控检索 - {escape(query)}</title></head><body>"
        f"<form action='/search'><input name='q' value='{escape(query)}'></form>"
        f"<h3 class='result-title'><a href='{escape(result_url, quote=True)}'>{escape(title)}</a></h3>"
        "<p>这是离线确定性检索页固定返回的第一条结果。</p>"
        "<h3 class='result-title'><a href='https://example.invalid/offline/second'>第二条无关结果</a></h3>"
        "</body></html>"
    )


class _LoopbackServer(ThreadingHTTPServer):
    daemon_threads = True

    def server_bind(self):
        socketserver.TCPServer.server_bind(self)
        host, port = self.server_address[:2]
        self.server_name = host
        self.server_port = port


class _ResultParser(HTMLParser):
    def __init__(self):
        super().__init__()
        self.results = []
        self._in_title = False
        self._href = None
        self._text = []

    def handle_starttag(self, tag, attrs):
        attrs = dict(attrs)
        if tag == "h3" and "result-title" in attrs.get("class", "").split():
            self._in_title = True
        elif tag == "a" and self._in_title:
            self._href = attrs.get("href")

    def handle_data(self, data):
        if self._in_title and self._href is not None:
            self._text.append(data)

    def handle_endtag(self, tag):
        if tag == "a" and self._in_title and self._href is not None:
            self.results.append(("".join(self._text).strip(), self._href))
            self._href = None
            self._text = []
        elif tag == "h3" and self._in_title:
            self._in_title = False


class SearchPage:
    """A fixed loopback-only search page with one deterministic first result."""

    def __init__(self, *, title=DEFAULT_TITLE, result_url=DEFAULT_RESULT_URL):
        self.title = title
        self.result_url = result_url
        self.requests = []
        page = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):
                parsed = urlparse(self.path)
                query = parse_qs(parsed.query).get("q", [""])[0]
                page.requests.append((parsed.path, query))
                if parsed.path != "/search":
                    self.send_error(404)
                    return
                body = _render_search_page(query, page.title, page.result_url).encode("utf-8")
                self.send_response(200)
                self.send_header("Content-Type", "text/html; charset=utf-8")
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, format, *args):
                return

        self._server = _LoopbackServer(("127.0.0.1", 0), Handler)
        self._thread = Thread(target=self._server.serve_forever, daemon=True)
        self._thread.start()

    @property
    def base_url(self):
        host, port = self._server.server_address[:2]
        return f"http://{host}:{port}"

    def close(self):
        self._server.shutdown()
        self._server.server_close()
        self._thread.join(2)


class ScenarioAdapter(FixtureAdapter):
    """Simulated multi-app desktop with real loopback HTTP and disk readback."""

    target = SCENARIO_TARGET
    capabilities = SCENARIO_CAPABILITIES
    deterministic = frozenset(CAPABILITY_ORDER)
    outcomes = SCENARIO_OUTCOMES

    def __init__(
        self,
        *,
        search_base_url,
        target_path,
        notes=DEFAULT_NOTES,
        query=DEFAULT_QUERY,
        epoch="offline-epoch",
    ):
        base = urlparse(search_base_url)
        if base.scheme != "http" or base.hostname not in {"127.0.0.1", "localhost"} or base.port is None:
            raise ValueError("offline scenario requires a loopback HTTP search page")
        self._search_host = base.hostname
        self._search_port = base.port
        self.search_base_url = search_base_url.rstrip("/")
        self.target_path = Path(target_path)
        self.notes = notes
        self.query = query
        self._epoch = epoch
        self._seq = 1
        self.snapshot = Observation(
            epoch=epoch, seq=1, hwnd=0, pid=0, instance=1,
            rect=(0, 0, 1000, 700), foreground=False, controls=(), taken=monotonic(),
        )
        self.sent: list[Operation] = []
        self._pending = None
        self._completed = set()
        self.notepad_open = False
        self.notepad_content = ""
        self.notepad_written = False
        self.browser_searched = False
        self.browser_query = ""
        self.browser_observed = None
        self.captured = None
        self._source_line = None
        self.source_appended = False
        self.saved = False
        self.reopened = False
        self.reopened_content = None
        self.file_writes = 0
        self.front = "none"
        self.dialog_open = False

    def observe(self):
        return self.snapshot

    def change(self, **changes):
        self.snapshot = replace(
            self.snapshot, seq=self.snapshot.seq + 1, taken=monotonic(), **changes,
        )
        return self.snapshot

    def _publish(self, *, hwnd, pid, controls):
        self._seq += 1
        self.snapshot = Observation(
            epoch=self._epoch, seq=self._seq, hwnd=hwnd, pid=pid, instance=1,
            rect=(0, 0, 1000, 700), foreground=hwnd != 0,
            controls=tuple(controls), taken=monotonic(),
        )
        return self.snapshot

    def _publish_notepad(self, patch):
        return self._publish(
            hwnd=1001, pid=501, controls=(Control("editor", (10, 10, 960, 620), patch),),
        )

    def _publish_browser(self, patch):
        return self._publish(
            hwnd=2001, pid=502, controls=(Control("results", (10, 50, 960, 620), patch),),
        )

    def _publish_viewer(self, patch):
        return self._publish(
            hwnd=4001, pid=503, controls=(Control("readback", (10, 10, 960, 610), patch),),
        )

    def _precondition(self, name):
        if name == "open_notepad":
            return not self.notepad_open and self.front == "none"
        if name == "write_notes":
            return (self.notepad_open and not self.notepad_written
                    and self.front == "notepad" and self.notepad_content == "")
        if name == "search_page":
            return self.notepad_open and self.notepad_written and not self.browser_searched and self.front == "notepad"
        if name == "capture_result":
            return (self.browser_searched and self.browser_observed is not None
                    and self.captured is None and self.front == "browser")
        if name == "append_source":
            return self.captured is not None and not self.source_appended and self.front == "browser"
        if name == "save_text":
            return (self.source_appended and not self.saved
                    and not self.target_path.exists() and self.front == "notepad")
        if name == "reopen_verify":
            return self.saved and not self.reopened and self.target_path.exists() and self.front == "notepad"
        return False

    def ready(self, goal, checkpoint, *, snapshot):
        if goal.target != self.target or goal.outcome not in self.outcomes:
            return False
        name = checkpoint.step.capability_id
        return name in goal.allowed and name not in goal.forbidden and self._precondition(name)

    def permits(self, snapshot, goal, operation, *, require_focus=True):
        if goal.target != self.target or operation.operation not in SCENARIO_CAPABILITIES:
            return False
        if operation.operation not in goal.allowed or operation.operation in goal.forbidden:
            return False
        if operation.control or operation.point is not None or operation.text is not None or operation.key is not None:
            return False
        return snapshot == self.observe() and self._precondition(operation.operation)

    def send(self, operation):
        if self._pending is not None:
            raise RuntimeError("scenario already has an outstanding operation")
        if not self._precondition(operation.operation):
            raise RuntimeError("scenario precondition changed before send")
        self.sent.append(operation)
        self._pending = operation
        if operation.operation == "save_text":
            self.dialog_open = True
        elif operation.operation == "reopen_verify":
            self.dialog_open = False

    def complete(self, action_id, *, status="ack", apply=True):
        receipt = ActionReceipt(action_id=action_id, status=status)
        operation = self._pending
        if operation is None or action_id != operation.action_id:
            raise ValueError("receipt does not match scenario operation")
        self._pending = None
        if operation.operation == "save_text":
            self.dialog_open = False
        if apply and status != "failed":
            self._apply(operation)
        return receipt

    def _apply(self, operation):
        name = operation.operation
        if not self._precondition(name):
            raise RuntimeError(f"scenario precondition lost: {name}")
        if name == "open_notepad":
            self.notepad_open = True
            self.notepad_content = ""
            self.notepad_written = False
            self.front = "notepad"
            self._publish_notepad("notepad-blank")
        elif name == "write_notes":
            self.notepad_content = self.notes
            self.notepad_written = True
            self._publish_notepad("notepad-written")
        elif name == "search_page":
            title, result_url = self._fetch_first_result()
            self.browser_searched = True
            self.browser_query = self.query
            self.browser_observed = (title, result_url)
            self.front = "browser"
            self._publish_browser(f"results:{title}")
        elif name == "capture_result":
            title, result_url = self.browser_observed
            self.captured = (title, result_url)
            self._source_line = f"来源：{title} {result_url}"
            self.front = "browser"
            self._publish_browser("results-captured")
        elif name == "append_source":
            self.notepad_content = self._expected_final_text()
            self.source_appended = True
            self.front = "notepad"
            self._publish_notepad("notepad-appended")
        elif name == "save_text":
            data = self.notepad_content
            with open(self.target_path, "x", encoding="utf-8", newline="\n") as handle:
                handle.write(data)
            self.file_writes += 1
            self.saved = True
            self.front = "notepad"
            self._publish_notepad("notepad-saved")
        elif name == "reopen_verify":
            disk = self.target_path.read_text(encoding="utf-8")
            self.reopened_content = disk
            self.reopened = True
            self.front = "viewer"
            self._publish_viewer("reopened-ok")
        else:
            raise RuntimeError(f"unknown scenario capability: {name}")
        self._completed.add(name)

    def _expected_final_text(self):
        if self._source_line is None:
            raise RuntimeError("source line not captured")
        return f"{self.notes}\n\n{self._source_line}"

    def _fetch_first_result(self):
        connection = HTTPConnection(self._search_host, self._search_port, timeout=3)
        path = "/search?q=" + quote(self.query)
        try:
            connection.request(
                "GET", path, headers={
                    "Host": f"{self._search_host}:{self._search_port}",
                    "Connection": "close",
                },
            )
            response = connection.getresponse()
            if response.status != 200:
                raise RuntimeError(f"unexpected search page status {response.status}")
            page_html = response.read().decode("utf-8")
        finally:
            connection.close()
        parser = _ResultParser()
        parser.feed(page_html)
        parser.close()
        if not parser.results:
            raise RuntimeError("offline search page contained no result")
        return parser.results[0]

    def verify(self, verifier_id, operation):
        if verifier_id != "readback" or operation.operation not in self._completed:
            return False
        name = operation.operation
        try:
            if name == "open_notepad":
                return self.notepad_open and self.front == "notepad" and self.notepad_content == ""
            if name == "write_notes":
                return self.notepad_written and self.notepad_content == self.notes
            if name == "search_page":
                return (
                    self.browser_searched and self.browser_query == self.query
                    and self.browser_observed == self._fetch_first_result()
                )
            if name == "capture_result":
                return (
                    self.captured is not None and self.captured == self.browser_observed
                    and self._source_line == f"来源：{self.captured[0]} {self.captured[1]}"
                )
            if name == "append_source":
                return self.source_appended and self.notepad_content == self._expected_final_text()
            if name == "save_text":
                return (
                    self.saved and self.file_writes == 1
                    and self.target_path.read_text(encoding="utf-8") == self.notepad_content
                    and self.notepad_content == self._expected_final_text()
                )
            if name == "reopen_verify":
                disk = self.target_path.read_text(encoding="utf-8")
                return self.reopened and self.reopened_content == disk == self._expected_final_text()
        except (OSError, RuntimeError, HTTPException):
            return False
        return False

    def goal_met(self, goal):
        if goal.target != self.target or goal.outcome not in self.outcomes or not self.reopened:
            return False
        try:
            disk = self.target_path.read_text(encoding="utf-8")
            return disk == self.reopened_content == self._expected_final_text()
        except (OSError, RuntimeError):
            return False
