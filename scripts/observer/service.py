"""Run COM and inference away from Tk, keep only the newest observation."""

from dataclasses import dataclass
import logging
import threading
import time

from .state import Edge, BLOCKED


@dataclass(frozen=True)
class Reading:
    state: str
    at: float
    ms: int = 0
    icons: tuple = ()
    saved: int = 0
    reason: str = ""


def watch(reader, model, store, publish, stop, *, waiting=False, limit=1800):
    from .windows import assess

    start = time.monotonic()
    edge = Edge()
    cache = {}
    saved = 0
    entered = False
    while not stop.is_set():
        begin = time.monotonic()
        if begin - start >= limit:
            publish(Reading("timeout", begin, saved=saved))
            return
        if not reader.valid():
            if entered or begin - start > 12:
                if store:
                    store.transition("changed")
                publish(Reading("changed", begin, saved=saved))
                return
            publish(Reading("focus", begin))
            stop.wait(0.15)
            continue
        entered = True
        frame, icons, evidence, added = assess(reader, model, store, not waiting, stop, cache)
        if stop.is_set():
            return
        saved += added
        now = time.monotonic()
        state = edge.update(frame, now)
        if state == "focus":
            state = "changed"
        if now - start >= limit:
            state = "timeout"
        if store:
            store.transition(state, evidence)
        publish(Reading(state, frame.at, round((now - begin) * 1000), tuple(icons), saved))
        if state in ("changed", "timeout", "stale") or waiting and (state in BLOCKED or state == "returned"):
            return
        stop.wait(max(0, 1 / 3 - (time.monotonic() - begin)))


class Observer:
    def __init__(self, target, *, learn=False, waiting=False, directory=None):
        self.target = target
        self.learn = learn
        self.waiting = waiting
        self.directory = directory
        self.stop = threading.Event()
        self.latest = None
        self.created = time.monotonic()
        self.worker = threading.Thread(target=self._run, daemon=True, name="Freefall perception")

    def start(self):
        self.worker.start()
        return self

    def _publish(self, reading):
        if not self.stop.is_set():
            self.latest = reading

    def read(self):
        now = time.monotonic()
        item = self.latest
        if item is None and now - self.created > 15:
            return Reading("failed", now, reason="加载感知模块超时")
        if item and item.state not in BLOCKED and now - item.at > 1.5:
            return Reading("stale", now)
        return item

    def _run(self):
        try:
            import ctypes
            import pythoncom

            pythoncom.CoInitialize()
            set_dpi = ctypes.windll.user32.SetThreadDpiAwarenessContext
            set_dpi.restype = ctypes.c_void_p
            old = set_dpi(ctypes.c_void_p(-4))
            try:
                self._session()
            finally:
                if old:
                    set_dpi(ctypes.c_void_p(old))
                pythoncom.CoUninitialize()
        except Exception as exc:
            # Never serialize exception strings from providers, UI labels or arbitrary windows.
            logging.warning("observer failure: %s", type(exc).__name__)
            reason = (
                "缺少感知依赖，请检查本机安装" if isinstance(exc, ImportError) else "请重新选择 Codex 或检查模型文件"
            )
            self._publish(Reading("failed", time.monotonic(), reason=reason + " · " + type(exc).__name__))

    def _session(self):
        from contextlib import ExitStack, closing
        from .samples import Store
        from .vision import Model
        from .windows import Reader

        with ExitStack() as stack:
            reader = stack.enter_context(closing(Reader(*self.target)))
            store = stack.enter_context(closing(Store(self.directory)))
            model = Model(store.load())
            watch(reader, model, store if self.learn else None, self._publish, self.stop, waiting=self.waiting)
