"""Narrow Win32/UIA reader. No keystrokes, invocation, window activation or desktop dumps."""

import ctypes as c
from ctypes import wintypes as wt
import hashlib
import time

from .state import Frame, LOOKUP, classify
from .vision import stop_glyph

CAPTION = {
    "最小化": "minus",
    "minimize": "minus",
    "最大化": "square",
    "maximize": "square",
    "还原": "overlap",
    "恢复": "overlap",
    "restore": "overlap",
    "关闭": "cross",
    "close": "cross",
}


def rect(bb):
    return bb.left, bb.top, bb.right, bb.bottom


def is_codex(hwnd, pid):
    import win32api
    import win32process as wp
    from pathlib import Path

    if wp.GetWindowThreadProcessId(hwnd)[1] != pid:
        return False
    proc = win32api.OpenProcess(0x1000, False, pid)
    path = c.create_unicode_buffer(2048)
    size = wt.DWORD(len(path))
    if not c.windll.kernel32.QueryFullProcessImageNameW(wt.HANDLE(int(proc)), 0, path, c.byref(size)):
        return False
    exe = Path(path.value)
    return exe.name.lower() in ("chatgpt.exe", "codex.exe") and exe.parent.parent.name.lower().startswith(
        "openai.codex_"
    )


def visible_box(box, window, source):
    x, y, r, b = box
    l, t, right, bottom = window
    if not (l <= x < r <= right and t <= y < b <= bottom and 8 <= r - x <= 96 and 8 <= b - y <= 96):
        return False
    if source == "caption":
        return x >= right - 340 and b <= t + 100
    return source == "composer" and y >= t + 0.55 * (bottom - t) and 0.70 <= (r - x) / (b - y) <= 1.35


class Reader:
    def __init__(self, hwnd, pid):
        import win32gui as wg
        import comtypes.client as cc
        import mss

        if not is_codex(hwnd, pid):
            raise ValueError("请先选中 Codex 窗口。")
        self.hwnd, self.pid = hwnd, pid
        self.wg = wg
        self.wnd = wg.GetWindowRect(hwnd)
        self.class_name = wg.GetClassName(hwnd)
        cc.gen_dir = None
        ui = cc.GetModule("UIAutomationCore.dll")
        self.ui = ui
        self.api = cc.CreateObject(ui.CUIAutomation, interface=ui.IUIAutomation)
        self.root = self.api.ElementFromHandle(hwnd)
        self.request = self.api.CreateCacheRequest()
        for prop in (
            "Name",
            "ClassName",
            "BoundingRectangle",
            "IsOffscreen",
            "ControlType",
            "IsEnabled",
            "ProcessId",
            "IsPassword",
        ):
            self.request.AddProperty(getattr(ui, "UIA_" + prop + "PropertyId"))

        def is_type(kind):
            return self.api.CreatePropertyCondition(ui.UIA_ControlTypePropertyId, kind)

        self.condition = self.api.CreateOrCondition(
            is_type(ui.UIA_ButtonControlTypeId), is_type(ui.UIA_ProgressBarControlTypeId)
        )
        self.shot = mss.MSS()

    def close(self):
        self.shot.close()

    def valid(self):
        import win32process as wp

        w, h = self.wg, self.hwnd
        return (
            w.GetForegroundWindow() == h
            and w.IsWindow(h)
            and not w.IsIconic(h)
            and w.IsWindowVisible(h)
            and w.GetClassName(h) == self.class_name
            and wp.GetWindowThreadProcessId(h)[1] == self.pid
            and w.GetWindowRect(h) == self.wnd
        )

    def unobscured(self, box):
        if not self.valid():
            return False
        l, t, r, b = box
        w = self.wg
        for x in (l + 2, (l + r) // 2, r - 3):
            for y in (t + 2, (t + b) // 2, b - 3):
                hit = w.WindowFromPoint((x, y))
                if not hit or w.GetAncestor(hit, 2) != self.hwnd:
                    return False
        # Reject even a narrow overlaid window between the hit-test points.
        above = w.GetWindow(self.hwnd, 3)  # GW_HWNDPREV
        while above:
            if w.IsWindowVisible(above) and not w.IsIconic(above):
                a, cx, d, e = w.GetWindowRect(above)
                if a < r and l < d and cx < b and t < e:
                    return False
            above = w.GetWindow(above, 3)
        return True

    def crop(self, item):
        from PIL import Image

        source, label, node, box = item
        if not visible_box(box, self.wnd, source) or not self.unobscured(box):
            return None

        def matches():
            return (
                node.CurrentProcessId == self.pid
                and not node.CurrentIsPassword
                and not node.CurrentIsOffscreen
                and node.CurrentName == node.CachedName
                and node.CurrentClassName == node.CachedClassName
                and rect(node.CurrentBoundingRectangle) == box
            )

        if not matches():
            return None
        snap = self.shot.grab(box)
        if not self.unobscured(box) or not matches():
            return None
        return Image.frombytes("RGB", snap.size, snap.rgb)

    def conversation(self, button):
        """Only bind to the actual thread pane, not to unrelated send buttons in side panels."""
        e = button
        for _ in range(6):
            e = self.api.ControlViewWalker.GetParentElement(e)
            if not e:
                break
            if "thread-scroll-container" in (e.CurrentClassName or "").split():
                return tuple(e.GetRuntimeId()), rect(e.CurrentBoundingRectangle)
        return (), None

    def scan(self, include_caption):
        start = time.monotonic()
        if not self.valid():
            return Frame("focus", at=start), []
        nodes = self.root.FindAllBuildCache(self.ui.TreeScope_Descendants, self.condition, self.request)
        found, composer, others = [], [], []
        for i in range(nodes.Length):
            n = nodes.GetElement(i)
            if n.CachedIsOffscreen or n.CachedIsPassword or n.CachedProcessId != self.pid:
                continue
            box = rect(n.CachedBoundingRectangle)
            x, y, r, b = box
            if r <= x or b <= y:
                continue
            if n.CachedControlType == self.ui.UIA_ProgressBarControlTypeId:
                others.append(("busy", box))
                continue
            cls = (n.CachedClassName or "").split()
            name = (n.CachedName or "").strip().casefold()
            if include_caption and name in CAPTION and "ChromeNodeCaptionButton" in cls:
                found.append(("caption", CAPTION[name], n, box))
                continue
            role = LOOKUP.get(name)
            if not role:
                continue
            if role in ("send", "voice", "run", "queue") and "size-token-button-composer" in cls:
                composer.append((role, n, box))
            elif n.CachedIsEnabled and role in ("approve", "deny", "retry", "run", "queue"):
                others.append((role, box))
        if not self.valid():
            return Frame("focus", at=start), []
        keys = set()
        roles = set()
        for role, node, box in composer:
            key, area = self.conversation(node)
            if not key:
                continue
            keys.add(key)
            roles.add(role)
            # A disabled stop button or a queued cancellation isn't evidence
            # that a new execution has started.
            if not node.CachedIsEnabled and role in ("run", "queue"):
                roles.discard(role)
                roles.add("busy")
            l, t, r, b = area
            roles.update(k for k, (x1, y1, x2, y2) in others if l <= (x1 + x2) / 2 <= r and t <= (y1 + y2) / 2 <= b)
            if role in ("send", "voice", "run"):
                found.append(("composer", "stop" if role == "run" else role, node, box))
        # Modal controls can replace the composer entirely.
        if len(keys) != 1 or len(composer) != 1:
            roles = {k for k, _ in others if k in ("approve", "deny", "retry")}
            return Frame(classify(roles), at=start), found[:3] if not composer else []
        session = (self.hwnd, self.pid, *next(iter(keys)))
        # Include modal blockers that can be drawn outside the thread bounds.
        roles.update(k for k, _ in others if k in ("approve", "deny"))
        return Frame(classify(roles), session, start), found


def assess(reader, model, store, include_caption, cancelled, memo):
    """Never use visual results to grant permission or infer success. Refresh state even on cache hits."""
    frame, items = reader.scan(include_caption)
    results = []
    evidence = None
    additions = 0
    for item in items:
        if cancelled.is_set():
            return Frame("stopped", at=frame.at), [], None, 0
        source, label, _, _ = item
        image = reader.crop(item)
        if image is None:
            if source == "composer" and frame.state == "idle":
                frame = Frame("unknown", frame.session, frame.at)
            continue
        key = source, label
        signature = (image.size, hashlib.sha256(image.tobytes()).digest())
        if key not in memo or memo[key][0] != signature:
            guess, score, method = model.predict(image)
            ident = None
            if store and not cancelled.is_set() and reader.valid():
                ident, added = store.capture(source, label, image, guess, score)
                additions += int(added)
            memo[key] = (signature, guess, score, method, ident)
        _, guess, score, method, ident = memo[key]
        results.append((label, guess, round(score, 3), method))
        if source == "composer":
            evidence = ident
            if frame.state == "idle" and (stop_glyph(image) or (guess == "stop" and method == "local")):
                frame = Frame("checking", frame.session, frame.at)
    if not reader.valid():
        return Frame("focus", at=frame.at), [], None, 0
    return frame, results, evidence, additions
