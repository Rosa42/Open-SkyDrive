"""Native operations for a single window. Invoke only in bounded worker processes."""

import ctypes
import os
from pathlib import Path
import time

from PIL import ImageGrab
import win32api
import win32gui as gui
import win32process
from pill_focus import external, guarded_backend, owner
from .core import Frame, Window, Refused, STATE, MOUSE, check_patch

from freefall._win32 import ensure_dpi_aware
from freefall.act.events import OSEvent
from freefall.act.windows import BUTTON_DOWN, BUTTON_UP, _mouse_input, virtual_key
from freefall.act.focus import _win32


def bind(hwnd, pid):
    if not hwnd or not pid or owner(hwnd) != pid or pid == os.getpid() or not gui.IsWindowVisible(hwnd):
        raise Refused("窗口已关闭或身份变化，请重新选择")
    handle = win32api.OpenProcess(0x1000, False, pid)
    try:
        born = win32process.GetProcessTimes(handle)["CreationTime"]
    finally:
        handle.Close()
    return Window(hwnd, pid, round(born.timestamp() * 1_000_000), gui.GetClassName(hwnd))


def check(w, *, active=True, iconic=False):
    if bind(w.hwnd, w.pid) != w or not gui.IsWindowEnabled(w.hwnd):
        raise Refused("窗口已变化或存在模态对话框")
    if not iconic and not external(w.hwnd):
        raise Refused("目标不可见或已最小化")
    if active and gui.GetForegroundWindow() != w.hwnd:
        raise Refused("前台窗口已改变")


def rect(w, desktop):
    if desktop:
        return gui.GetWindowRect(w.hwnd)
    l, t = gui.ClientToScreen(w.hwnd, (0, 0))
    _, _, a, b = gui.GetClientRect(w.hwnd)
    return l, t, l + a, t + b


def capture(w, epoch, seq, desktop=False):
    ensure_dpi_aware()
    check(w, active=desktop)
    box = rect(w, desktop)
    l, t, r, b = box
    if not (r > l and b > t and (r - l) * (b - t) <= 33_554_432):
        raise Refused("目标窗口尺寸不支持")
    taken = time.monotonic()
    image = (
        ImageGrab.grab(bbox=box, include_layered_windows=True, all_screens=True)
        if desktop
        else ImageGrab.grab(window=w.hwnd)
    )
    check(w, active=desktop)
    if rect(w, desktop) != box or image.size != (r - l, b - t):
        raise Refused("窗口或缩放已改变，等待新画面")
    return Frame(w, box, epoch, seq, taken, image, desktop)


def receiver(w):
    thread = win32process.GetWindowThreadProcessId(w.hwnd)[0]
    api = _win32()
    info = api.GUITHREADINFO(cbSize=ctypes.sizeof(api.GUITHREADINFO))
    if not api.user32.GetGUIThreadInfo(thread, ctypes.byref(info)) or not info.hwndFocus:
        raise Refused("未找到键盘焦点，请先在目标内点击输入框")
    if gui.GetAncestor(info.hwndFocus, 2) != w.hwnd or owner(info.hwndFocus) != w.pid:
        raise Refused("焦点不属于目标窗口")
    if (
        gui.GetClassName(info.hwndFocus).lower().startswith(("edit", "richedit"))
        and gui.GetWindowLong(info.hwndFocus, -16) & 0x20
    ):
        raise Refused("不向密码框输入")
    return info.hwndFocus


def native_text(hwnd):
    # Only called on an explicitly bound, focused native Edit. The surrounding
    # write worker has a hard timeout for unresponsive applications.
    from ctypes import wintypes

    # 256 printable Unicode characters may occupy 512 UTF-16 code units.
    data = ctypes.create_unicode_buffer(514)
    read = ctypes.WinDLL("user32").SendMessageW
    read.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPVOID]
    read(hwnd, 0x000D, len(data), data)
    return data.value


def automation(w):
    import comtypes.client as client

    client.gen_dir = None
    u = client.GetModule(str(Path(os.environ["SystemRoot"]) / "System32" / "UIAutomationCore.dll"))
    api = client.CreateObject(u.CUIAutomation, interface=u.IUIAutomation)
    return u, api, api.ElementFromHandle(w.hwnd)


def pattern(el, u, name):
    value = el.GetCurrentPattern(getattr(u, "UIA_" + name + "PatternId"))
    if value:
        return value.QueryInterface(getattr(u, "IUIAutomation" + name + "Pattern"))
    return None


def named(w, label, ctx, edit=False):
    u, api, root = ctx
    condition = api.CreatePropertyCondition(u.UIA_NamePropertyId, label)
    if edit:
        condition = api.CreateAndCondition(
            condition, api.CreatePropertyCondition(u.UIA_ControlTypePropertyId, u.UIA_EditControlTypeId)
        )
    hits = root.FindAll(u.TreeScope_Descendants, condition)
    if hits.Length == 0:
        return None
    if hits.Length != 1:
        raise Refused("多个同名控件，请按画面选择")
    el = hits.GetElement(0)
    if el.CurrentProcessId != w.pid or el.CurrentIsPassword or not el.CurrentIsEnabled or el.CurrentIsOffscreen:
        raise Refused("控件不可用、受保护或不在当前进程")
    return el


def hit(w, pos):
    child = gui.WindowFromPoint(pos)
    if not child or gui.GetAncestor(child, 2) != w.hwnd or owner(child) != w.pid or not gui.IsWindowEnabled(child):
        raise Refused("该位置被遮挡或已移出窗口")
    return child


def probe(w, label):
    """Read only. Missing or unusable metadata never grants dispatch."""
    ensure_dpi_aware()
    check(w, active=False)
    ctx = automation(w)
    el = named(w, label, ctx)
    if el is not None:
        if pattern(el, ctx[0], "Invoke"):
            return "P0"
        # The preview can cover the actual hit point. Query it only once
        # the panel is out of the way, then recheck right before dispatch.
        return "P1"
    return ""


def check_grounding(req, frame, epoch):
    """Repeat the adaptive binding inside the worker, including after Journal.claim."""
    from .scene import scan

    w = req.target
    bound = req.grounding
    l, t, r, b = bound.box
    point = ((l + r) // 2, (t + b) // 2)
    pos = frame.screen(point)
    nodes = scan(w, frame.rect)
    hits = [node for node in nodes if node.box[0] <= point[0] < node.box[2]
            and node.box[1] <= point[1] < node.box[3]]
    if req.runtime:
        if (len(hits) != 1 or hits[0].key != req.runtime or hits[0].box != bound.box
                or hits[0].label != req.label or not hits[0].allowed):
            raise Refused("控件身份或命中已改变")
    elif hits or req.kind != "click" or point != req.point:
        raise Refused("画面目标与控件冲突")
    live = capture(w, epoch, frame.seq + 1, False)
    check_patch(frame, live, point, bounds=bound.box)
    check(w)
    frame.fresh(w, epoch, 30)
    if hit(w, pos) != bound.child:
        raise Refused("命中窗口已改变")
    if req.kind in {"type", "set"}:
        if (receiver(w) != bound.child or gui.GetClassName(bound.child).lower() != "edit"
                or gui.GetWindowLong(bound.child, -16) & 0x800 or native_text(bound.child)):
            raise Refused("输入焦点或内容已改变")


def prepare(req, frame, epoch, focus, pill_pid, stopped):
    ensure_dpi_aware()
    w = req.target
    kind = req.kind
    if w.pid in (pill_pid, os.getpid()):
        raise Refused("不能操作药丸自身")

    def base():
        if stopped():
            raise Refused("已停止")
        check(w, active=kind != "restore", iconic=kind in STATE)

    if kind in STATE:
        check(w, active=False, iconic=True)

        def reached():
            check(w, active=False, iconic=True)
            return bool(gui.IsIconic(w.hwnd)) == (kind == "minimize")

        if reached():
            return "P0", base, None, reached
        base()
        u, _, el = automation(w)
        state = pattern(el, u, "Window")
        if not state or (kind == "minimize" and not state.CurrentCanMinimize):
            raise Refused("窗口不支持该控件调用，可改用实拍选点")

        def verify():
            for _ in range(20):
                if reached():
                    return True
                if stopped():
                    break
                time.sleep(0.04)
            return False

        return "P0", base, lambda: state.SetWindowVisualState(2 if kind == "minimize" else 0), verify

    base()
    if frame is None:
        raise Refused("缺少实时取景")
    frame.fresh(w, epoch, 30)

    def fresh():
        base()
        if rect(w, frame.desktop) != frame.rect:
            raise Refused("窗口位置或大小变化")
        frame.fresh(w, epoch, 30)

    route = "P2"
    point = req.point
    semantic = None
    key_verify = None
    if kind in ("invoke", "set") or (kind == "type" and req.runtime):
        ctx = automation(w)
        u, api, _ = ctx
        is_edit = kind in ("set", "type")
        el = named(w, req.label, ctx, is_edit)
        if el is None:
            raise Refused("没有对应控件，请用 OCR 定位或直接选点")
        if req.runtime and tuple(el.GetRuntimeId()) != req.runtime:
            raise Refused("审批后目标控件已被替换")

        def semantic():
            if req.grounding:
                check_grounding(req, frame, epoch)
            other = named(w, req.label, ctx, is_edit)
            if other is None or not api.CompareElements(other, el):
                raise Refused("控件身份已改变")
            if req.grounding and is_edit and other.CurrentNativeWindowHandle != req.grounding.child:
                raise Refused("输入框身份已改变")
            fresh()

        if is_edit:
            value = pattern(el, u, "Value")
            if value and value.CurrentIsReadOnly:
                raise Refused("输入框只读")
            if kind == "set" and value:
                return "P0", semantic, lambda: value.SetValue(req.text), lambda: value.CurrentValue == req.text
            focus = receiver(w)
            if not req.runtime or el.CurrentNativeWindowHandle != focus or gui.GetClassName(focus).lower() != "edit":
                raise Refused("键入需要已聚焦的原生 Edit 控件")
            kind = "type"

            def key_verify():
                for _ in range(15):
                    if receiver(w) == focus and native_text(focus) == req.text:
                        return True
                    if stopped():
                        break
                    time.sleep(0.04)
                return False
        else:
            invoke = pattern(el, u, "Invoke")
            if invoke:
                return "P0", semantic, invoke.Invoke, None
            pos, ok = el.GetClickablePoint()
            if not ok:
                raise Refused("控件没有可用命中点，请按画面选点")
            point = (pos.x - frame.rect[0], pos.y - frame.rect[1])
            kind = "click"
            route = "P1"

    def guard():
        fresh()
        if any(win32api.GetAsyncKeyState(k) & 0x8000 for k in (0x10, 0x11, 0x12, 0x5B, 0x5C, 0x1B)):
            raise Refused("请松开修饰键或 Esc")
        if kind in MOUSE:
            if hit(w, pos) != child:
                raise Refused("点位所属控件发生变化")
        elif not focus or receiver(w) != focus:
            raise Refused("键盘焦点已变化")

    backend = guarded_backend(pill_pid, before_input=guard)
    if kind in MOUSE:
        pos = frame.screen(point)
        child = hit(w, pos)
        if req.grounding:
            l, t, r, b = req.grounding.box
            if child != req.grounding.child or not (l <= point[0] < r and t <= point[1] < b):
                raise Refused("命中点不在已确认控件内")

        def dispatch_guard():
            if req.grounding and semantic is None:
                check_grounding(req, frame, epoch)
            if semantic is not None:
                semantic()
                actual, ok = el.GetClickablePoint()
                if not ok or (actual.x, actual.y) != pos:
                    raise Refused("控件命中点变化")
            live = capture(w, epoch, frame.seq + 1, frame.desktop)
            live.fresh(w, epoch)
            check_patch(frame, live, point)
            guard()

        def pointer():
            if kind in ("up", "down"):
                backend.post(OSEvent("scroll", x=pos[0], y=pos[1], dy=3 if kind == "up" else -3))
                return
            button = "right" if kind == "right" else "left"
            # Balance each button in one SendInput call, even when a stop follows.
            for _ in range(2 if kind == "double" else 1):
                backend._dispatch(
                    [*backend._move_inputs(*pos), _mouse_input(BUTTON_DOWN[button]), _mouse_input(BUTTON_UP[button])]
                )

        return route, dispatch_guard, pointer, None

    def keyboard():
        if kind == "type":
            backend.post(OSEvent("unicode", text=req.text))
        else:
            vk = virtual_key("delete" if kind == "backspace" else kind.removesuffix("_arrow"))
            backend._dispatch(backend._vk_inputs(vk, False) + backend._vk_inputs(vk, True))

    def keyboard_guard():
        if key_verify:
            semantic()
            if native_text(focus) or gui.GetWindowLong(focus, -16) & 0x800:
                raise Refused("仅允许向空白、可写输入框键入")
        guard()

    return route, keyboard_guard, keyboard, key_verify
