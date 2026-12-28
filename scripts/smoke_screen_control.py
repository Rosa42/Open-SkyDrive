"""Opt-in Windows integration check. Only interacts with a disposable child window."""

import ctypes
from ctypes import wintypes
import os
from pathlib import Path
import subprocess
import sys
import tempfile
import time

import win32api
import win32con as wc
import win32gui as gui
from screen_control.core import Request, Journal
from screen_control.worker import CTX, Worker, sample, dispatch, locate, suggest
from screen_control.windows import bind, capture, receiver, ensure_dpi_aware


def fixture():
    def event(hwnd, msg, wp, lp):
        if msg == wc.WM_COMMAND and (wp & 65535) == 20 and wp >> 16 == 0:
            gui.SetWindowText(hwnd, str(int(gui.GetWindowText(hwnd)) + 1))
            return 0
        if msg == wc.WM_DESTROY:
            gui.PostQuitMessage(0)
            return 0
        return gui.DefWindowProc(hwnd, msg, wp, lp)

    cls = gui.WNDCLASS()
    cls.hInstance = win32api.GetModuleHandle(None)
    cls.lpszClassName = "SkyDriveFixture"
    cls.lpfnWndProc = event
    cls.hbrBackground = wc.COLOR_WINDOW + 1
    atom = gui.RegisterClass(cls)
    hwnd = gui.CreateWindow(atom, "0", wc.WS_OVERLAPPEDWINDOW, 140, 190, 490, 310, 0, 0, cls.hInstance, None)

    def add(kind, label, x, y, index, flags=0):
        return gui.CreateWindow(
            kind, label, wc.WS_CHILD | wc.WS_VISIBLE | flags, x, y, 185, 42, hwnd, index, cls.hInstance, None
        )

    add("STATIC", "&Input", 28, 12, 8)
    edit = add("EDIT", "", 28, 56, 10, wc.WS_BORDER | wc.WS_TABSTOP | wc.ES_AUTOHSCROLL)
    add("BUTTON", "Run", 28, 128, 20, wc.WS_TABSTOP)
    add("STATIC", "Marker", 245, 128, 21, wc.SS_NOTIFY)
    gui.ShowWindow(hwnd, wc.SW_SHOW)
    gui.SetWindowPos(hwnd, wc.HWND_TOPMOST, 0, 0, 0, 0, wc.SWP_NOMOVE | wc.SWP_NOSIZE)
    gui.UpdateWindow(hwnd)
    gui.SetFocus(edit)
    ctypes.windll.user32.SetForegroundWindow(hwnd)
    print(hwnd, edit, os.getpid(), flush=True)
    gui.PumpMessages()


def read_text(edit):
    data = ctypes.create_unicode_buffer(256)
    user = ctypes.WinDLL("user32")
    user.SendMessageW.argtypes = [wintypes.HWND, wintypes.UINT, wintypes.WPARAM, wintypes.LPVOID]
    user.SendMessageW(edit, wc.WM_GETTEXT, len(data), data)
    return data.value


def preview_only(hwnd, pid, folder, live=False):
    from pill_ui import Pill, tk
    from pill_local_ui import LOCAL, HYBRID, DESKTOP
    import pill_screen

    pill_screen.DATA = folder / "profile"
    root = tk.Tk()
    app = Pill(root)
    try:
        for mode in (LOCAL,) if live else (LOCAL, HYBRID, DESKTOP):
            app.local_panel.mode(mode)
            app.target = (hwnd, pid)
            app.entry.delete(0, "end")
            app.entry.insert("end", "看屏")
            app.run(False)
            panel = app.screen
            assert panel is not None, app.note.get()
            deadline = time.monotonic() + 6
            while panel.seq < 4 and time.monotonic() < deadline:
                root.update()
                time.sleep(0.015)
            assert panel.frame and panel.frame.target.pid == pid and panel.frame.seq >= 3
            assert panel.photo and panel.dialog.winfo_viewable()
            print(mode, "preview", panel.frame.seq, "frames", panel.frame.image.size)
            if mode == LOCAL and not live:
                assert suggest(panel.frame, "Run") == ("P0", None)
                assert suggest(panel.frame, "Marker") == ("P1", None)
                if os.environ.get("SKYDRIVE_TEST_OCR") == "1":
                    print("PP-OCR", locate(panel.frame, "Run"), flush=True)
            if live:
                from unittest.mock import patch

                def wait_for(condition, panel=panel):
                    deadline = time.monotonic() + 13
                    while not condition() and time.monotonic() < deadline:
                        root.update()
                        time.sleep(0.02)
                    assert condition(), panel.status.get()

                def step(action, point=None, panel=panel, wait_for=wait_for):
                    wait_for(lambda: panel.frame is not None)
                    panel.action.set(action)
                    panel.point = point
                    panel.dialog.focus_force()
                    root.update()
                    assert panel.w == bind(hwnd, pid) and panel.w.klass == "SkyDriveFixture"
                    with patch.object(pill_screen.messagebox, "askyesno", return_value=True):
                        panel.execute.invoke()
                        wait_for(lambda: not panel.busy)
                        print("Pill button", action, panel.status.get(), flush=True)
                        assert panel.pending and panel.pending[2] == "sent"
                        panel.review.invoke()

                panel.name.set("Run")
                count = int(gui.GetWindowText(hwnd))
                step("按控件名点击")
                assert int(gui.GetWindowText(hwnd)) == count + 1
                step("单击", (166, 75))
                panel.text.set("OK")
                step("输入文字")
                assert read_text(gui.GetDlgItem(hwnd, 10)).endswith("OK")
            panel.close()
            root.update()
            assert not app.busy
    finally:
        root.destroy()


def run(hwnd, edit, pid, folder):
    w = bind(hwnd, pid)
    assert w.klass == "SkyDriveFixture"

    def activate():
        # Desktop sessions may deny SetForegroundWindow. Activate only our own
        # visible edit, after verifying the actual hit and child PID.
        from screen_control.windows import hit, guarded_backend, _mouse_input

        pos = gui.ClientToScreen(hwnd, (43, 78))

        def own_edit():
            if hit(w, pos) != edit:
                raise RuntimeError("fixture obscured")

        backend = guarded_backend(os.getpid(), own_edit)
        time.sleep(0.18)
        backend._dispatch([*backend._move_inputs(*pos), _mouse_input(2), _mouse_input(4)])
        time.sleep(0.2)

    journal = Journal(folder / "demo.sqlite")
    preview = Worker(sample, w, "smoke")
    try:
        for n in range(3):
            shot = preview.call((n, False))
            assert shot.target == w and shot.seq == n
        if os.environ.get("SKYDRIVE_TEST_OCR") == "1":
            print("PP-OCR", locate(shot, "Run"), flush=True)
    finally:
        preview.close()

    def perform(kind, expected, desktop=False, **kw):
        frame = None
        focus = None
        if not gui.IsIconic(hwnd):
            if gui.GetForegroundWindow() != hwnd:
                activate()
            time.sleep(0.12)
            if gui.GetForegroundWindow() != hwnd:
                raise RuntimeError(
                    f"fixture not foreground, cursor={gui.GetCursorPos()}, expected {gui.ClientToScreen(hwnd, (43, 78))}"
                )
            frame = capture(w, "smoke", 1, desktop)
            if kind == "type":
                focus = receiver(w)
        req = Request(w, kind, **kw)
        result = dispatch(journal.path, req, frame, "smoke", focus, CTX.Event())
        print(kind, result, flush=True)
        assert result.status == expected
        time.sleep(0.12)
        if expected == "sent":
            assert journal.reviewed(w, req.action_id)
        return result.route

    gui.ShowWindow(hwnd, wc.SW_MINIMIZE)
    time.sleep(0.2)
    perform("restore", "verified")
    assert perform("set", "verified", label="Input", text="Trial") == "P0"
    assert read_text(edit) == "Trial"
    assert perform("invoke", "sent", label="Run") == "P0"
    assert gui.GetWindowText(hwnd) == "1"
    assert perform("invoke", "sent", label="Marker") == "P1"
    assert perform("click", "sent", point=(100, 145)) == "P2"
    assert gui.GetWindowText(hwnd) == "2"
    left, top, *_ = gui.GetWindowRect(hwnd)
    x, y = gui.ClientToScreen(hwnd, (160, 75))
    assert perform("click", "sent", desktop=True, point=(x - left, y - top)) == "P2"
    assert receiver(w) == edit
    assert perform("type", "sent", text="中文") == "P2"
    assert read_text(edit) == "Trial中文", "unexpected text in isolated edit"
    perform("minimize", "verified")
    assert gui.IsIconic(hwnd)
    perform("minimize", "verified")
    perform("restore", "verified")
    assert not gui.IsIconic(hwnd)
    preview_only(hwnd, pid, folder, live=True)
    print("PASS - native UIA, pointer, screen crop, keyboard and state readback")


def main():
    import multiprocessing

    multiprocessing.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    if sys.argv[1:] == ["--target"]:
        fixture()
        return
    if sys.argv[1:] not in (["--live-fixture"], ["--preview-only"]):
        raise SystemExit("Use --preview-only or --live-fixture to test against a temporary local window.")
    with tempfile.TemporaryDirectory() as path:
        child = subprocess.Popen(
            [sys.executable, __file__, "--target"],
            stdout=subprocess.PIPE,
            text=True,
            creationflags=subprocess.CREATE_NO_WINDOW,
        )
        hwnd, edit, pid = map(int, child.stdout.readline().split())
        try:
            if sys.argv[1] == "--preview-only":
                preview_only(hwnd, pid, Path(path))
            else:
                run(hwnd, edit, pid, Path(path))
        finally:
            from pill_focus import owner

            if owner(hwnd) == pid and gui.GetClassName(hwnd) == "SkyDriveFixture":
                gui.PostMessage(hwnd, wc.WM_CLOSE, 0, 0)
            child.wait(3)


if __name__ == "__main__":
    main()
