"""The evaluator's isolated display and pointer backend for Freefall.

All synchronous Playwright operations, including setup and teardown, run
on one worker. Policy code receives frames and public instructions only.
"""

from __future__ import annotations

from concurrent.futures import ThreadPoolExecutor
from contextlib import ExitStack
from pathlib import Path
from threading import Event, Lock, get_ident
from time import perf_counter
from typing import Callable

from arena_host import ArenaHost
from PIL import Image

from freefall.act.events import OSEvent
from freefall.capture.capturer import CaptureEnded
from freefall.types import DisplayGeometry


class ProductArena:
    """One prepared browser per attempt. There is no system input backend."""

    name = "arena-headless"
    isolated_surface = True

    def __init__(self, task: str, *, chrome: str, render: str = "d3d11"):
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
        self.events: list[dict] = []
        self.check_before_post: Callable[[], bool] | None = None

    @property
    def display(self) -> DisplayGeometry:
        return DisplayGeometry(1, 0, 0, 1280, 800, 1.0)

    @property
    def finished(self) -> bool:
        return self._settled.is_set()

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
        self._host = self._stack.enter_context(ArenaHost(chrome=self._chrome, audio=False, render=self._render))
        return self._host.prepare(self._task)

    def _call(self, method, *args):
        with self._lock:
            if self._pool is None or self._closed or get_ident() == self._owner:
                raise RuntimeError("browser unavailable or reentrant call")
            request = self._pool.submit(method, *args)
        return request.result()

    def start(self):
        self._call(self._start)

    def _start(self):
        if self._closed or self._started or self._failed:
            raise RuntimeError("attempt already started")
        self._failed = True  # An unacknowledged start cannot be retried.
        self._host.start()
        self._failed = False
        self._started = True

    def _active(self):
        if self._closed or not self._started or self.finished or self._failed:
            raise RuntimeError("no active attempt")

    def grab(self, display: DisplayGeometry, max_edge: int) -> Image.Image:
        if display != self.display or type(max_edge) is not int or max_edge < 1:
            raise ValueError("invalid display request")
        raw = self._call(self._capture)
        image = Image.frombytes("RGB", (1280, 800), raw, "raw", "BGR")
        if max_edge < 1280:
            image.thumbnail((max_edge, max_edge))
        return image

    def _capture(self):
        self._active()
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
        raw = pixels.tobytes()
        self._failed = False
        return raw

    def post(self, event: OSEvent):
        if type(event) is not OSEvent:
            raise ValueError("invalid pointer event")
        kind, x, y = event.kind, event.x, event.y
        if (
            kind not in ("mouse_move", "mouse_down", "mouse_up")
            or type(x) not in (float, int)
            or type(y) not in (float, int)
            or not (0 <= x < 1280 and 96 <= y < 800)
            or event != OSEvent(kind, x, y)
        ):
            raise ValueError("only plain left pointer events in the play area are supported")
        # Freeze the request before handing it to the worker.
        self._call(self._post, kind, x, y)

    def _post(self, kind, x, y):
        if kind == "mouse_up":
            if not self._held or self._point != (x, y):
                raise RuntimeError("no matching press to release")
            self._release()
            return
        self._active()
        if self._held:
            raise RuntimeError("dragging is forbidden")
        previous, self._point = self._point, None
        if self._host.intermission:
            raise RuntimeError("intermission inputs are forbidden")
        if kind == "mouse_down" and previous != (x, y):
            raise RuntimeError("press needs a matching move")
        check = self.check_before_post
        if check is not None and check() is not True:
            raise RuntimeError("input no longer current")
        # Serialize commitment with close, without holding the lock while
        # waiting for the browser or calling the external freshness check.
        with self._lock:
            self._active()
            self._failed = True  # Do not replay an action after a transport error.
        if kind == "mouse_move":
            self._host.move(x, y)
        else:
            self._host.down()
            self._held = True
        self._point = x, y
        self._failed = False
        self.events.append(dict(kind=kind, x=x, y=y, t=perf_counter()))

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
