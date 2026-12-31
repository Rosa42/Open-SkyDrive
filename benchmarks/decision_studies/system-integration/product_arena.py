"""Freefall's isolated display and pointer backend with optional keyboard and ASR.

All synchronous Playwright operations, including setup and teardown, run
on one worker. Policy code receives frames, public instructions and ASR events.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
import re
from threading import Event, Lock, get_ident
from time import perf_counter
from typing import Callable

from arena_audio import ArenaAudio
from arena_host import ArenaHost
from PIL import Image

from freefall.act.events import OSEvent
from freefall.act.keys import KEY_CODES
from freefall.capture.capturer import CaptureEnded
from freefall.types import DisplayGeometry

# Each field must fit one product unicode event. No arbitrary spreadsheet expressions.
_VALUE = re.compile(r"(?:0|[1-9][0-9]{0,10})(?:\.[0-9]{1,5})?|=SUM\(([A-Z]{1,2})[1-9][0-9]{0,3}:\1[1-9][0-9]{0,3}\)")
_WAIT_S = 1.0


class ProductArena:
    """One prepared browser per attempt. There is no system input backend."""

    name = "arena-headless"
    isolated_surface = True

    def __init__(self, task: str, *, chrome: str, render: str = "d3d11", keyboard=False, recognizer=None):
        self._task, self._chrome, self._render = task, chrome, render
        self._lock = Lock()
        self._pool = None
        self._owner = None
        self._closed = False
        self._started = False
        self._settled = Event()
        self._saved = False
        self._failed = False
        self._point = None
        self._held = False
        self._keyboard = keyboard is True
        self._recognizer = recognizer
        self._audio = None
        self._inputs_disabled = Event()
        self._typed = False
        self._key_up = Event()
        self._key_up.set()
        self.events: list[dict] = []
        self.check_before_post: Callable[[], bool] | None = None

    @property
    def display(self) -> DisplayGeometry:
        return DisplayGeometry(1, 0, 0, 1280, 800, 1.0)

    @property
    def finished(self) -> bool:
        return self._settled.is_set()

    @property
    def isolated_fields(self) -> bool:
        """Configuration only. Authorization and ASR liveness are checked per input."""
        return self._keyboard and self._recognizer is not None

    def __enter__(self):
        with self._lock:
            if self._pool is not None or self._closed:
                raise RuntimeError("one browser per attempt")
            self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="arena-browser")
            opened = self._pool.submit(self._prepare)
        try:
            self.instructions = opened.result()
        except BaseException:
            self.close()
            raise
        return self

    def _prepare(self):
        self._owner = get_ident()
        self._stack = ExitStack()
        self._host = self._stack.enter_context(
            ArenaHost(chrome=self._chrome, audio=self._recognizer is not None, render=self._render)
        )
        return self._host.prepare(self._task)

    def _call(self, method, *args, timeout=None):
        with self._lock:
            if self._pool is None or self._closed or get_ident() == self._owner:
                raise RuntimeError("browser unavailable or reentrant call")
            request = self._pool.submit(method, *args)
        try:
            return request.result(timeout=timeout)
        except TimeoutError:
            self._inputs_disabled.set()
            request.cancel()
            raise

    def start(self):
        self._call(self._start)

    def _start(self):
        if self._closed or self._started or self._failed:
            raise RuntimeError("attempt already started")
        self._failed = True  # An unacknowledged start cannot be retried.
        if self._recognizer is not None:
            self._audio = self._stack.enter_context(
                ArenaAudio(self._host.browser, recognizer=self._recognizer, browser_executable=self._chrome)
            )
        self._host.start()
        self._failed = False
        self._started = True

    def _active(self):
        if self._closed or not self._started or self.finished or self._failed:
            raise RuntimeError("no active attempt")

    def poll_audio(self):
        """Poll on the owner because ArenaAudio also checks the Playwright page scope."""
        if self._audio is None:
            return []
        if get_ident() == self._owner:
            return self._poll_audio()  # A final pre-post check cannot wait for its own worker.
        return self._call(self._poll_audio, timeout=_WAIT_S)

    def _poll_audio(self):
        try:
            events = self._audio.poll()
            if any(event["kind"] == "error" for event in events):
                self._inputs_disabled.set()
            return events
        except BaseException:
            self._inputs_disabled.set()
            raise

    def grab(self, display: DisplayGeometry, max_edge: int) -> Image.Image:
        if display != self.display or type(max_edge) is not int or max_edge < 1:
            raise ValueError("invalid display request")
        raw = self._call(self._capture, timeout=_WAIT_S)
        if raw is None:
            # Settlement would make host.key_up invalid. Wait outside the serial
            # worker so that the queued matching key release can run immediately.
            if not self._key_up.wait(_WAIT_S):
                self._inputs_disabled.set()
                raise TimeoutError("key release overdue")
            raw = self._call(self._capture, timeout=_WAIT_S)
            if raw is None:
                self._inputs_disabled.set()
                raise RuntimeError("new press during capture")
        image = Image.frombytes("RGB", (1280, 800), raw, "raw", "BGR")
        if max_edge < 1280:
            image.thumbnail((max_edge, max_edge))
        return image

    def _capture(self):
        self._active()
        if not self._key_up.is_set():
            return None
        self._failed = True
        pixels = self._host.grab_image()
        if self._host.finished:
            self._settled.set()
            self._failed = False
            raise CaptureEnded("attempt settled")
        if pixels is None or pixels.shape != (800, 1280, 3) or pixels.dtype != "uint8":
            raise RuntimeError("invalid capture")
        if self._host.intermission and not self._held:
            self._point = None
            if self._typed:
                self._inputs_disabled.set()  # The pending edit lost its target.
        raw = pixels.tobytes()
        self._failed = False
        return raw

    def post(self, event: OSEvent):
        if type(event) is not OSEvent:
            raise ValueError("invalid input event")
        check = self.check_before_post
        kind, x, y = event.kind, event.x, event.y
        if self._keyboard and kind == "unicode":
            value = event.text
            if type(value) is not str or not _VALUE.fullmatch(value) or event != OSEvent(kind, text=value):
                raise ValueError("invalid field input")
            return self._call(self._post_key, kind, value, check)
        if self._keyboard and kind in ("key_down", "key_up"):
            if event != OSEvent(kind, key="return", keycode=KEY_CODES["return"]):
                raise ValueError("only unmodified Enter is supported")
            return self._call(self._post_key, kind, None, check)
        if (
            kind not in ("mouse_move", "mouse_down", "mouse_up")
            or type(x) not in (float, int)
            or type(y) not in (float, int)
            or not (0 <= x < 1280 and 96 <= y < 800)
            or event != OSEvent(kind, x, y)
        ):
            raise ValueError("only plain left pointer events in the play area are supported")
        # Freeze the request before handing it to the worker.
        self._call(self._post, kind, x, y, check)

    def _post(self, kind, x, y, check):
        if kind == "mouse_up":
            if not self._held or self._point != (x, y):
                raise RuntimeError("no matching press to release")
            self._release()
            return
        self._active()
        if self._held or self._typed:
            raise RuntimeError("unfinished pointer or field input")
        previous, self._point = self._point, None
        if self._host.intermission:
            raise RuntimeError("intermission inputs are forbidden")
        if kind == "mouse_down" and previous != (x, y):
            raise RuntimeError("press needs a matching move")
        self._commit(check)
        if kind == "mouse_move":
            self._host.move(x, y)
        else:
            self._host.down()
            self._held = True
        self._point = x, y
        self._failed = False
        self.events.append(dict(kind=kind, x=x, y=y, t=perf_counter()))

    def _commit(self, check):
        if self._inputs_disabled.is_set() or self.check_before_post is not check:
            raise RuntimeError("input approval invalidated")
        if check is None and (self._keyboard or self._audio is not None):
            raise RuntimeError("missing input approval")
        if check is not None and check() is not True:
            raise RuntimeError("input no longer current")
        # Serialize commitment with close, without holding the lock while
        # waiting for the browser or calling the external freshness check.
        with self._lock:
            self._active()
            if self._inputs_disabled.is_set() or self.check_before_post is not check:
                raise RuntimeError("input approval changed")
            self._failed = True  # An unacknowledged operation cannot be replayed.

    def _post_key(self, kind, value, check):
        if kind == "key_up":
            if self._key_up.is_set():
                raise RuntimeError("no matching key press")
            self._release_key()
            return
        self._active()
        if self._held or self._host.intermission or not self._key_up.is_set() or self._typed != (kind == "key_down"):
            raise RuntimeError("unexpected field input")
        self._point = None
        self._commit(check)
        if kind == "unicode":
            self._host.type_text(value)
            self._typed = True
            self.events.append(dict(kind=kind, length=len(value), t=perf_counter()))
        else:
            self._host.key_down("Enter")
            self._key_up.clear()
            self.events.append(dict(kind=kind, key="return", t=perf_counter()))
        self._failed = False

    def _release_key(self):
        try:
            self._host.key_up("Enter")
        except BaseException:
            self._failed = True
            raise
        finally:
            self._key_up.set()  # Never retry an uncertain key-up.
        self._typed = False
        self.events.append(dict(kind="key_up", key="return", t=perf_counter()))

    def _release(self):
        if not self._held:
            return
        x, y = self._point
        # Keep a release possible after expiration or settlement. Never replay
        # a release whose receipt was lost; closing the browser ends the attempt.
        self._held = False
        self._point = None
        try:
            if self.finished or self._closed:
                if not self._host.release_held():
                    raise RuntimeError("unconfirmed release")
            else:
                self._host.up()
        except BaseException:
            self._failed = True
            raise
        self.events.append(dict(kind="mouse_up", x=x, y=y, t=perf_counter()))

    def save_result(self, folder: Path):
        return self._call(self._save, Path(folder))

    def _save(self, folder):
        if not self.finished or self._saved or self._failed:
            raise RuntimeError("no new completed result")
        self._saved = True
        self._release()
        return self._host.save_result(folder)

    def _shutdown(self):
        try:
            if not self._key_up.is_set():
                self._release_key()
            self._release()
        finally:
            self._stack.close()

    def close(self):
        with self._lock:
            if self._closed:
                return
            if get_ident() == self._owner:
                raise RuntimeError("cannot close recursively on the browser worker")
            self._closed = True
            if self._pool is None:
                return
            closed = self._pool.submit(self._shutdown)
        try:
            closed.result()
        finally:
            self._pool.shutdown()

    def __exit__(self, *exc):
        self.close()
