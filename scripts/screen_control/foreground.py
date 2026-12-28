"""Thread-owned, process-independent lock for the current Windows desktop."""

from contextlib import contextmanager
from threading import local

from .core import Refused

_state = local()


@contextmanager
def foreground(*, worker=False):
    import win32event

    # Windows lets the owning thread reacquire a mutex. A nested delivery
    # is a new job even if entered from an event callback on that thread.
    if getattr(_state, "active", False):
        if not worker:
            raise Refused("当前线程正在交付另一任务")
        yield
        return
    handle = win32event.CreateMutex(None, False, r"Local\OpenSkyDrive.Foreground.v1")
    try:
        status = win32event.WaitForSingleObject(handle, 0)
        if status not in (0, 128):
            raise Refused("其他任务正在操作前台，已暂停。请稍后核对并恢复")
        _state.active = True
        try:
            yield
        finally:
            _state.active = False
            win32event.ReleaseMutex(handle)
    finally:
        handle.Close()
