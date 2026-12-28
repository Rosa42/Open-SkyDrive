"""Windows focus checks for the pill and its short-lived task process."""

import ctypes as c
from ctypes import wintypes as w
import os
from time import monotonic

api = c.WinDLL("user32", use_last_error=True)
api.GetForegroundWindow.restype = api.FindWindowW.restype = w.HWND
api.GetWindowThreadProcessId.argtypes = [w.HWND, w.LPDWORD]
api.WindowFromPoint.argtypes = [w.POINT]
api.WindowFromPoint.restype = w.HWND
api.GetWindowTextW.argtypes = [w.HWND, w.LPWSTR, c.c_int]
for fn in (api.IsWindowVisible, api.IsIconic, api.SetForegroundWindow):
    fn.argtypes = [w.HWND]

TITLE = "Freefall · Control computer"
STOP = "焦点不在目标窗口，已停止。请先点击目标窗口，再回到药丸执行。"


def owner(hwnd):
    pid = w.DWORD()
    if hwnd:
        api.GetWindowThreadProcessId(hwnd, c.byref(pid))
    return pid.value


def external(hwnd, pill_pid=0):
    pid = owner(hwnd)
    if not pid or pid in (os.getpid(), pill_pid):
        return False
    if not api.IsWindowVisible(hwnd) or api.IsIconic(hwnd):
        return False
    title = c.create_unicode_buffer(128)
    api.GetWindowTextW(hwnd, title, len(title))
    return title.value not in (TITLE, "Freefall · 确认操作", "Freefall · 实际执行")


def guarded_backend(pill_pid, before_input=None):
    # Only the worker has src on PYTHONPATH. The desktop UI also imports
    # owner/external, but does not load Freefall or initialize automation.
    import pill_trace as trace
    from freefall.act.windows import WindowsBackend, INPUT_KEYBOARD, KEYEVENTF_KEYUP

    class PillBackend(WindowsBackend):
        typing = None
        sent = 0
        previous_click = None

        def block(self, reason, state):
            trace.log("input.blocked", reason=reason, sent=self.sent, before=self.typing, after=trace.describe(state))
            raise PermissionError(STOP)

        def _dispatch(self, inputs):
            # Re-check at every character boundary, including across UTF-16 chunks.
            down = any(i.type == INPUT_KEYBOARD and not (i.ki.dwFlags & KEYEVENTF_KEYUP) for i in inputs)
            if down:
                state = trace.focus()
                if not external(api.GetForegroundWindow(), pill_pid):
                    self.block("unsafe_foreground", state)
                if self.typing is not None:
                    if trace.changed(self.typing, state):
                        self.block("focus_changed", state)
                    for field in ("control", "child"):
                        if self.typing.get(field) is None:
                            self.typing[field] = state.get(field)
            if before_input is not None:
                before_input()
            super()._dispatch(inputs)
            if down and self.typing is not None:
                self.sent += 1

        def post(self, event):
            if event.kind in ("sleep", "mouse_move", "mouse_drag"):
                return super().post(event)
            state = trace.focus()
            if event.kind == "unicode":
                if self.typing is None:
                    self.typing = state
                    self.sent = 0
                trace.log("text.chunk", chars=len(event.text or ""), offset=self.sent, focus=trace.describe(state))
            else:
                # A following Return submits the text. Keep its receiver bound
                # through _dispatch, including the final focus sample.
                if event.kind == "key_down" and event.key == "return" and self.typing is not None:
                    if trace.changed(self.typing, state):
                        self.block("submit_focus_changed", state)
                else:
                    self.typing = None
                trace.log("input.event", kind=event.kind, x=event.x, y=event.y, focus=trace.describe(state))
            try:
                self.checked_post(event)
            except Exception as e:
                trace.log("input.error", kind=event.kind, error=type(e).__name__, winerror=getattr(e, "winerror", None))
                raise
            if event.kind == "unicode":
                after = trace.focus()
                trace.log("text.sent", count=self.sent, focus=trace.describe(after))
                if trace.changed(self.typing, after):
                    self.block("focus_changed", after)

        def checked_post(self, event):
            click = None
            if event.kind in ("mouse_down", "scroll"):
                point = w.POINT()
                if event.x is None or event.y is None:
                    if not api.GetCursorPos(c.byref(point)):
                        raise PermissionError(STOP)
                else:
                    point = w.POINT(round(event.x), round(event.y))
                target = api.WindowFromPoint(point)
                pid = owner(target)
                trace.log("pointer.target", hwnd=target, pid=pid, x=point.x, y=point.y)
                if pid in (0, pill_pid, os.getpid()):
                    self.block("unsafe_pointer_target", trace.focus())
                if event.kind == "mouse_down":
                    receiver = (pid, target, point.x, point.y, event.button)
                    now = monotonic()
                    if event.click_state > 1:
                        last = self.previous_click
                        if not last or last[0] != receiver or last[1] + 1 != event.click_state:
                            self.block("click_target_changed", trace.focus())
                        if (now - last[2]) * 1000 > api.GetDoubleClickTime():
                            self.block("click_expired", trace.focus())
                    click = (receiver, event.click_state, now)
            super().post(event)
            if event.kind != "mouse_up":
                self.previous_click = click

    return PillBackend()
