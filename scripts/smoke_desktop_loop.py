"""Test the real local models with an isolated native window. No personal applications."""

from contextlib import contextmanager
import ctypes
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import threading
import time

import win32api
import win32con as wc
import win32gui as gui
from pill_focus import owner
from screen_control.core import Journal
from screen_control.scene import View
from screen_control.loop import Controller, parse
from screen_control.windows import bind, ensure_dpi_aware
from smoke_screen_control import read_text

TASK = "填写 Input 为 demo，然后点击 Run 等待出现 Ready，然后点击 Launch 等待出现 Finished"
CLASS = "SkyDriveAutonomyFixture"


def fixture(rich=False):
    counts = [0, 0]

    def paint(dc):
        gui.FillRect(dc, (242, 134, 422, 188), gui.GetSysColorBrush(wc.COLOR_3DFACE))
        gui.DrawTextW(dc, "Launch", -1, (242, 134, 422, 188), wc.DT_CENTER | wc.DT_VCENTER | wc.DT_SINGLELINE)

    def event(h, msg, wp, lp):
        if msg == wc.WM_SETFOCUS:
            gui.SetFocus(gui.GetDlgItem(h, 10))
            return 0
        if msg == wc.WM_COMMAND and wp & 65535 == 20 and wp >> 16 == 0:
            counts[0] += 1
            gui.SetWindowText(state, "Ready" if gui.GetWindowText(edit) == "demo" else "Invalid")
        elif msg == wc.WM_LBUTTONUP and 242 < lp & 65535 < 422 and 134 < lp >> 16 < 188:
            counts[1] += 1
            gui.SetWindowText(state, "Finished" if gui.GetWindowText(state) == "Ready" else "Invalid")
        elif msg == wc.WM_PAINT:
            dc, ps = gui.BeginPaint(h)
            paint(dc)
            gui.EndPaint(h, ps)
            return 0
        elif msg == wc.WM_PRINTCLIENT:
            paint(wp)
            return 0
        elif msg == wc.WM_DESTROY:
            gui.PostQuitMessage(0)
            return 0
        else:
            return gui.DefWindowProc(h, msg, wp, lp)
        gui.SetWindowText(h, f"Actions {counts[0]} {counts[1]}")
        return 0

    cls = gui.WNDCLASS()
    cls.hInstance = win32api.GetModuleHandle(None)
    cls.lpszClassName = CLASS
    cls.lpfnWndProc = event
    cls.hbrBackground = wc.COLOR_WINDOW + 1
    atom = gui.RegisterClass(cls)
    h = gui.CreateWindow(atom, "Actions 0 0", wc.WS_OVERLAPPEDWINDOW, 60, 145, 510, 365, 0, 0, cls.hInstance, None)

    def add(kind, label, x, y, index, flags=0):
        return gui.CreateWindow(
            kind, label, wc.WS_CHILD | wc.WS_VISIBLE | flags, x, y, 178, 42, h, index, cls.hInstance, None
        )

    add("STATIC", "&Input", 25, 12, 8)
    if rich:
        ctypes.WinDLL("msftedit.dll")
    edit = add("RICHEDIT50W" if rich else "EDIT", "", 25, 59, 10, wc.WS_BORDER | wc.WS_TABSTOP | wc.ES_AUTOHSCROLL)
    add("BUTTON", "Run", 25, 138, 20, wc.WS_TABSTOP)
    add("BUTTON", "Preview", 240, 59, 24, wc.WS_TABSTOP)
    state = add("STATIC", "Waiting", 25, 224, 32)
    gui.SetWindowPos(h, wc.HWND_TOPMOST, 0, 0, 0, 0, wc.SWP_NOMOVE | wc.SWP_NOSIZE)
    gui.ShowWindow(h, wc.SW_SHOW)
    gui.UpdateWindow(h)
    gui.SetFocus(edit)
    ctypes.windll.user32.SetForegroundWindow(h)
    print(h, os.getpid(), flush=True)
    gui.PumpMessages()


@contextmanager
def target(active, *, rich=False):
    child = subprocess.Popen(
        [sys.executable, __file__, "--target-rich" if rich else "--target"],
        creationflags=subprocess.CREATE_NO_WINDOW,
        stdout=subprocess.PIPE,
        text=True,
    )
    h, pid = map(int, child.stdout.readline().split())
    try:
        w = bind(h, pid)
        if w.klass != CLASS:
            raise RuntimeError("not a fixture")
        if active:
            gui.ShowWindow(h, wc.SW_MINIMIZE)
            time.sleep(0.18)
            gui.ShowWindow(h, wc.SW_RESTORE)
            ctypes.windll.user32.SetForegroundWindow(h)
            time.sleep(0.3)
            if gui.GetForegroundWindow() != h:
                from screen_control.windows import hit, guarded_backend, _mouse_input

                pos = gui.ClientToScreen(h, (52, 70))

                def own_edit():
                    if hit(w, pos) != gui.GetDlgItem(h, 10):
                        raise RuntimeError("fixture obscured")

                backend = guarded_backend(os.getpid(), own_edit)
                backend._dispatch([*backend._move_inputs(*pos), _mouse_input(2), _mouse_input(4)])
                time.sleep(0.15)
            if gui.GetForegroundWindow() != h:
                raise RuntimeError("fixture inactive")
        yield w
    finally:
        if owner(h) == pid and gui.GetClassName(h) == CLASS:
            gui.PostMessage(h, wc.WM_CLOSE, 0, 0)
        child.wait(5)


def verify(w):
    assert gui.GetWindowText(w.hwnd) == "Actions 1 1", gui.GetWindowText(w.hwnd)
    assert read_text(gui.GetDlgItem(w.hwnd, 10)) == "demo"
    assert read_text(gui.GetDlgItem(w.hwnd, 32)) == "Finished"


def run(w, path, live, keyboard=False):
    stop = threading.Event()
    view = View(w, "demo").start()
    try:
        snap = view.read(stop, need_ocr=True, timeout=12)
        print(
            "UIA",
            snap.uia,
            view.problem,
            "OCR",
            snap.ocr,
            [(e.label, e.role, e.source, e.allowed) for e in snap.items],
            flush=True,
        )
        assert snap.uia and snap.ocr
        assert any(e.label == "Launch" and e.source == "ocr" for e in snap.items)
        if live:
            db = Journal(path / "actions.db")
            task = TASK.replace("填写", "键入") if keyboard else TASK
            results = Controller(db, stop, lambda s: print(s, flush=True)).run(parse(task), view, w, "demo")
            print(results, flush=True)
            assert [(r.route, r.source) for r in results] == [
                ("P2" if keyboard else "P0", "uia"),
                ("P0", "uia"),
                ("P2", "ocr"),
            ]
            assert db.pending(w) is None
            verify(w)
            print("PASS · 4B + UIA + OCR + SendInput, verified by the target")
    finally:
        view.close()


def pill(w, path, skill_test=False):
    from unittest.mock import patch
    from pill_ui import Pill, tk
    import pill_screen

    root = tk.Tk()
    app = Pill(root)
    try:
        with (
            patch.object(pill_screen, "DATA", path / "profile"),
            patch.object(pill_screen.messagebox, "askyesno", return_value=True) as approve,
            patch.object(pill_screen.simpledialog, "askstring", side_effect=["示例窗操作,启动样例", "demo"]),
        ):
            app.target = (w.hwnd, w.pid)
            app.entry.insert(0, "自主 " + TASK)
            app.run(not skill_test)
            panel = app.screen
            assert panel and panel.w == w and w.klass == CLASS
            if skill_test:
                panel.job.set(TASK.replace("demo", "old-value"))
                panel.save_skill()
                profile = panel.library
                scope = pill_screen.scope_for(w)
                saved = profile.resolve(scope, "启动样例")
                assert b"old-value" not in profile.path.read_bytes()
                assert profile.stats(saved)[0] == 0
                panel.job.set("匹配技能 启动样例操作")
                panel.run_button.invoke()
            deadline = time.monotonic() + 50
            while time.monotonic() < deadline and (not approve.called or panel.busy):
                root.update()
                time.sleep(0.015)
            print("Pill:", panel.status.get(), flush=True)
            assert not panel.busy and not panel.pending and approve.call_count == 1
            assert "已核验 3 步" in panel.status.get()
            verify(w)
            if skill_test:
                print("Skill v1", profile.stats(saved)[:2])
                assert profile.stats(saved)[:2] == (1, 1)
            panel.close()
            for th in panel.view.workers:
                th.join(5)
                assert not th.is_alive()
    finally:
        root.destroy()


def main():
    multiprocessing.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    if sys.argv[1:] in (["--target"], ["--target-rich"]):
        fixture(rich=sys.argv[1] == "--target-rich")
        return
    if sys.argv[1:] not in (["--sense"], ["--live-fixture"], ["--pill"], ["--keyboard"], ["--skill"]):
        raise SystemExit("Use --sense, --pill, --skill, --keyboard or --live-fixture")
    live = sys.argv[1] != "--sense"
    with TemporaryDirectory() as d, target(live) as w:
        if sys.argv[1] in ("--pill", "--skill"):
            pill(w, Path(d), sys.argv[1] == "--skill")
        else:
            run(w, Path(d), live, sys.argv[1] == "--keyboard")


if __name__ == "__main__":
    main()
