"""Per-window observation. Neither UIA nor OCR has an input channel to the desktop."""

from contextlib import suppress
from dataclasses import dataclass, field
from hashlib import blake2b
import io
import json
import os
import subprocess
import threading
import time

from .core import Frame, Refused
from .worker import Worker, sample, ocr_paths


@dataclass(frozen=True)
class Element:
    label: str
    role: str
    box: tuple[int, int, int, int]
    key: tuple = ()
    source: str = "uia"
    allowed: bool = True

    @property
    def center(self):
        x, y, r, b = self.box
        return (x + r) // 2, (y + b) // 2


@dataclass(frozen=True)
class Snapshot:
    frame: Frame
    items: tuple[Element, ...]
    uia: bool
    ocr: bool
    # Keep the source clock even when identical pixels allow reuse of an older result.
    uia_capture: tuple[int, float] | None = field(default=None, compare=False)
    ocr_capture: tuple[int, float] | None = field(default=None, compare=False)

    def contains(self, label):
        return any(e.allowed and e.label.casefold() == label.casefold() for e in self.items)


def fuse(nodes, lines):
    """Coordinates are client pixels. OCR can corroborate, never override, a UIA denial."""
    from dataclasses import replace

    items = list(nodes)
    for line in lines:
        box = tuple(map(int, line["box"]))
        name = line["text"].strip()
        if not name or len(name) > 100 or len(box) != 4 or not name.isprintable():
            continue
        l, t, r, b = box
        if not (0 <= l < r and 0 <= t < b):
            continue
        item = Element(name, "text", box, source="ocr", allowed=0.90 <= line["confidence"] <= 1)
        x, y = item.center
        overlaps = []
        for i, node in enumerate(nodes):
            left, top, right, bottom = node.box
            if left <= x < right and top <= y < bottom:
                overlaps.append(i)
        if not overlaps:
            items.append(item)
        elif item.allowed:
            for i in overlaps:
                node = items[i]
                if node.role != "edit" and node.label.casefold() != name.casefold():
                    items[i] = replace(node, allowed=False)
    return tuple(items)


def icons(nodes, frame):
    """Small unnamed buttons can be described, never authorized by shape alone."""
    from .icons import hint
    from dataclasses import replace

    result = list(nodes)
    budget = 8
    for i, node in enumerate(nodes):
        if not budget or node.role != "button" or node.label:
            continue
        l, t, r, b = node.box
        if 10 <= r - l <= 80 and 10 <= b - t <= 80:
            budget -= 1
            try:
                label = hint(frame, node.center)
            except Exception:
                break
            if label != "无法区分":
                result[i] = replace(node, label=label, source="icon", allowed=False)
    return tuple(result)


def scan(w, box):
    from .windows import automation, check, rect, ensure_dpi_aware

    ensure_dpi_aware()
    check(w, active=False)
    if rect(w, False) != box:
        raise Refused("窗口已移动")
    u, api, root = automation(w)
    roles = {
        getattr(u, "UIA_" + kind + "ControlTypeId"): kind.lower()
        for kind in (
            "Edit",
            "Button",
            "Hyperlink",
            "CheckBox",
            "Text",
            "MenuItem",
            "TabItem",
            "ListItem",
            "RadioButton",
        )
    }
    cache = api.CreateCacheRequest()
    for prop in (
        "Name",
        "BoundingRectangle",
        "IsPassword",
        "IsEnabled",
        "IsOffscreen",
        "ProcessId",
        "ControlType",
        "RuntimeId",
    ):
        cache.AddProperty(getattr(u, "UIA_" + prop + "PropertyId"))
    cond = None
    for code in roles:
        clause = api.CreatePropertyCondition(u.UIA_ControlTypePropertyId, code)
        cond = clause if cond is None else api.CreateOrCondition(cond, clause)
    hits = root.FindAllBuildCache(u.TreeScope_Descendants, cond, cache)
    result = []
    l, t, r, b = box
    for i in range(min(512, hits.Length)):
        el = hits.GetElement(i)
        bounds = el.CachedBoundingRectangle
        if el.CachedIsOffscreen or not (l <= bounds.left < bounds.right <= r and t <= bounds.top < bounds.bottom <= b):
            continue
        coords = (bounds.left - l, bounds.top - t, bounds.right - l, bounds.bottom - t)
        role = roles.get(el.CachedControlType, "text")
        enabled = bool(el.CachedIsEnabled and not el.CachedIsPassword and el.CachedProcessId == w.pid)
        name = "" if el.CachedIsPassword else (el.CachedName or "").strip()
        if not name.isprintable() or len(name) > 100:
            name = ""
        runtime = tuple(el.GetCachedPropertyValue(u.UIA_RuntimeIdPropertyId))
        result.append(Element(name, role, coords, runtime, allowed=bool(name and enabled and runtime)))
    check(w, active=False)
    return tuple(result)


def tree(channel, w):
    try:
        while True:
            box = channel.recv()
            try:
                result = scan(w, box)
            except Exception as error:
                result = type(error).__name__
            channel.send(result)
    except (EOFError, OSError):
        pass


# One local model per session. Only send client images to the pinned lab.
_OCR_SERVICE = """
import cv2, json, numpy as np, runpy, sys
reader=runpy.run_path(sys.argv[1])['ScreenOCR'](backend='cpu')
src=sys.stdin.buffer
while True:
    header=src.readline()
    if not header: break
    image=cv2.imdecode(np.frombuffer(src.read(int(header)),dtype=np.uint8),cv2.IMREAD_COLOR)
    print(json.dumps(reader.read(image)['lines'],ensure_ascii=True),flush=True)
"""


class TextReader:
    def __init__(self):
        self.proc = None

    def read(self, image):
        if not self.proc or self.proc.poll() is not None:
            exe, script = ocr_paths()
            self.proc = subprocess.Popen(
                [str(exe), "-I", "-c", _OCR_SERVICE, str(script)],
                stdin=subprocess.PIPE,
                stdout=subprocess.PIPE,
                stderr=subprocess.DEVNULL,
                creationflags=subprocess.CREATE_NO_WINDOW,
                env={k: v for k, v in os.environ.items() if not k.endswith(("_TOKEN", "_KEY", "_SECRET"))},
            )
        buf = io.BytesIO()
        image.save(buf, format="PNG", compress_level=1)
        data = buf.getvalue()
        proc = self.proc
        watchdog = threading.Timer(10, self.close)
        watchdog.start()
        try:
            proc.stdin.write(str(len(data)).encode() + b"\n" + data)
            proc.stdin.flush()
            return json.loads(proc.stdout.readline(2_000_000))
        finally:
            watchdog.cancel()

    def close(self):
        proc = self.proc
        if proc:
            if proc.poll() is None:
                with suppress(OSError, subprocess.TimeoutExpired):
                    proc.terminate()
                    proc.wait(2)
            for stream in (proc.stdin, proc.stdout):
                with suppress(OSError, ValueError):
                    stream.close()


class View:
    """Three single-slot readers. Late results must agree with the source pixels."""

    def __init__(self, w, epoch):
        self.w = w
        self.epoch = epoch
        self.stopping = threading.Event()
        self.changed = threading.Condition()
        self.latest = None
        self.controls = self.words = None
        self._ocr_after = 0.0
        self.samples = Worker(sample, w, epoch)
        self.ui = Worker(tree, w)
        self.ocr = TextReader()
        self.problem = ""
        self.workers = []

    def start(self):
        for fn in (self._frames, self._controls, self._words):
            th = threading.Thread(target=fn, daemon=True)
            th.start()
            self.workers.append(th)
        return self

    def close(self):
        self.stopping.set()
        with self.changed:
            self.changed.notify_all()
        self.ocr.close()
        for th in self.workers:
            th.join(4)

    def _frames(self):
        seq = 0
        try:
            while not self.stopping.is_set():
                start = time.monotonic()
                seq += 1
                try:
                    frame = self.samples.call((seq, False))
                    if not isinstance(frame, Frame):
                        raise Refused("目标没有可用画面")
                    frame.fresh(self.w, self.epoch)
                    key = (frame.rect, blake2b(frame.image.tobytes(), digest_size=16).digest())
                    value = (key, frame)
                except Exception:
                    value = None
                with self.changed:
                    self.latest = value
                    self.changed.notify_all()
                self.stopping.wait(max(0, (1 / 3 if value else 0.7) - (time.monotonic() - start)))
        finally:
            self.samples.close()

    def _next(self, last, ocr):
        with self.changed:

            def ready():
                if self.stopping.is_set() or not self.latest:
                    return self.stopping.is_set()
                key, frame = self.latest
                if not ocr:
                    return frame.seq != last
                return key != last or (
                    self.words is not None and self.words[2][1] <= self._ocr_after < frame.taken
                )

            self.changed.wait_for(ready)
            return None if self.stopping.is_set() else self.latest

    def _controls(self):
        seq = None
        try:
            while pair := self._next(seq, False):
                key, frame = pair
                seq = frame.seq
                try:
                    nodes = self.ui.call(frame.rect, timeout=1.8)
                    if isinstance(nodes, str):
                        self.problem = nodes
                        nodes = None
                except Exception as exc:
                    self.problem = type(exc).__name__
                    nodes = None
                with self.changed:
                    self.controls = (key, frame.taken, nodes, frame.seq)
                    self.changed.notify_all()
        finally:
            self.ui.close()

    def _words(self):
        key = None
        try:
            while pair := self._next(key, True):
                key, frame = pair
                try:
                    lines = self.ocr.read(frame.image)
                except Exception:
                    lines = None
                with self.changed:
                    self.words = (key, lines, (frame.seq, frame.taken))
                    self.changed.notify_all()
        finally:
            self.ocr.close()

    def frame(self):
        with self.changed:
            return self.latest[1] if self.latest else None

    def read(self, stop, *, after=0, need_ocr=False, timeout=5):
        end = time.monotonic() + timeout
        with self.changed:
            while not self.stopping.is_set() and not stop.is_set() and time.monotonic() < end:
                if self.latest and self.controls:
                    key, frame = self.latest
                    ref, taken, nodes, seq = self.controls
                    text_ready = self.words is not None and self.words[0] == key
                    if ref == key and taken > after and time.monotonic() - taken < 1.5 and (not need_ocr or text_ready):
                        if need_ocr and self.words[2][1] <= after:
                            # A matching digest can predate the action. The single OCR worker
                            # coalesces waiters and publishes its original source stamp.
                            self._ocr_after = max(self._ocr_after, after)
                            self.changed.notify_all()
                            self.changed.wait(0.05)
                            continue
                        lines = self.words[1] if text_ready else None
                        uia_capture = (seq, taken) if nodes is not None else None
                        ocr_capture = self.words[2] if lines is not None else None
                        frame.fresh(self.w, self.epoch)
                        break
                self.changed.wait(0.05)
            else:
                raise Refused("已停止" if stop.is_set() else "未得到最新的界面证据，请看屏核对")
        return Snapshot(frame, fuse(icons(nodes or (), frame), lines or ()), nodes is not None, lines is not None,
                        uia_capture, ocr_capture)
