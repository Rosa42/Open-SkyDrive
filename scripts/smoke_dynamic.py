"""Hard process exits around an isolated Win32 UIA write. No user's document is opened."""

import os
from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import subprocess
import multiprocessing
import sys
from unittest.mock import patch

import win32gui as gui
from composition.engine import Runtime, Refused
from composition.recovery import pending, resume, Gate
from composition.local import Local
from screen_control.core import Request, Journal, execute
from screen_control.windows import ensure_dpi_aware, native_text, check, automation, pattern, bind
from smoke_desktop_loop import target, CLASS
from test_composition import dual

TEXT = "isolated-09"


class TestWindow(Local):
    def __init__(self, folder, w, cut):
        super().__init__(w)
        self.journal_path = folder / "actions.db"
        self.cut = cut
        self.page = w, gui.GetDlgItem(w.hwnd, 10)

    def create(self, instruction):
        assert self.cut
        return TEXT

    def open_editor(self, stop):
        assert self.cut
        return self.page

    def inspect_page(self, page):
        return "empty" if self.page == page and not native_text(page[1]) else "changed"

    def activate_page(self, page):
        check(page[0], active=False)
        assert self.inspect_page(page) == "empty"

    def insert(self, page, text, stop):
        w, editor = page
        req = Request(w, "type", text=text, action_id=self.action_id)

        def guard():
            check(w, active=False)
            assert page == self.page and w.klass == CLASS and gui.GetDlgItem(w.hwnd, 10) == editor
            assert not native_text(editor)

        def prepare():
            guard()
            u, api, _ = automation(w)
            value = pattern(api.ElementFromHandle(editor), u, "Value")

            def write():
                value.SetValue(text)
                if self.cut == "sent":
                    os._exit(79)

            return "P0", guard, write, lambda: native_text(editor) == text

        result = execute(req, Journal(self.journal_path), prepare, stop.is_set)
        assert result.status == "verified", result
        if self.cut == "receipt":
            os._exit(79)
        return result


def interrupt(folder, w, cut):
    rt = Runtime(folder / "state.db", TestWindow(folder, w, cut))
    stop = threading.Event()
    p = rt.preview(dual(), stop)
    real = rt._mark

    def mark(run, node, state):
        real(run, node, state)
        if cut == "before" and node.op == "editor.open_new" and state == "verified":
            # Record page identity before interruption using the ordinary stop boundary.
            stop.set()
        if cut == "after" and node.op == "editor.insert" and state == "verified":
            os._exit(79)

    with patch.object(rt, "_mark", side_effect=mark):
        try:
            rt.deliver(p, stop, approved=True, path=folder / "saved.txt", gate=Gate(w, "Run"))
        except Refused:
            if cut == "before" and stop.is_set():
                os._exit(79)
            raise
    raise AssertionError("missed cut")


def verify(folder, w, cut):
    rc = subprocess.run(
        [sys.executable, __file__, "--child", str(folder), str(w.hwnd), str(w.pid), cut], timeout=40
    ).returncode
    assert rc == 79, rc
    rt = Runtime(folder / "state.db", TestWindow(folder, w, None))
    (t,) = pending(rt)
    path = folder / "saved.txt"
    assert t.states["$gate"] == "verified" and not path.exists()
    assert native_text(gui.GetDlgItem(w.hwnd, 10)) == ("" if cut == "before" else TEXT)
    try:
        result = resume(rt, t, threading.Event(), approved=True, path=path, text=TEXT, gate=Gate(w, "Run"))
    except Refused as exc:
        assert cut == "sent" and not path.exists(), exc
    else:
        assert cut != "sent" and result["copy"] == "verified" and path.read_text() == TEXT
    assert native_text(gui.GetDlgItem(w.hwnd, 10)) == TEXT
    with closing(Journal(rt.io.journal_path).connect()) as db:
        assert db.execute("SELECT count(*) FROM action").fetchone() == (1,)
    print(cut, t.states, "->", rt.states(t.run), flush=True)


def pill_recovery(folder):
    from pill_ui import Pill, tk
    from composition import panel
    from screen_control.core import Result
    from unittest.mock import Mock
    import time

    saved = folder / "restore.txt"
    stop = threading.Event()
    adapter = Mock()
    adapter.create.return_value = TEXT

    def write(*args):
        stop.set()
        return Result("verified", "P0", "ok")

    adapter.insert.side_effect = write
    rt = Runtime(folder / "composition.db", adapter)
    p = rt.preview(dual(), stop)
    try:
        rt.deliver(p, stop, path=saved, approved=True)
    except Refused:
        pass
    (ticket,) = pending(rt)
    assert ticket.states["write"] == "verified" and not saved.exists()
    root = tk.Tk()
    app = Pill(root)
    try:
        with (
            patch.object(panel.local_llama, "DATA", folder),
            patch.object(panel.local_llama, "prepare"),
            patch.object(panel.simpledialog, "askinteger", return_value=1) as choose,
            patch.object(panel.messagebox, "showinfo") as info,
            patch.object(panel.simpledialog, "askstring", return_value=TEXT),
            patch.object(panel.filedialog, "asksaveasfilename", return_value=str(saved)),
            patch.object(panel.messagebox, "askyesno", side_effect=[False, True]),
            patch.object(panel.Local, "open_editor", side_effect=AssertionError("repeated editor")),
        ):
            app.entry.insert(0, "恢复组合")
            app.run(False)
            assert "只读" in info.call_args.args[0] and not choose.called and not saved.exists()
            app.run(True)
            deadline = time.monotonic() + 15
            while app.busy and time.monotonic() < deadline:
                root.update()
                time.sleep(0.02)
            assert "全文核验一致" in app.note.get(), app.note.get()
            assert saved.read_text() == TEXT and not pending(rt)
            print("Pill recovery OK")
    finally:
        root.destroy()


if __name__ == "__main__":
    ensure_dpi_aware()
    multiprocessing.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    if sys.argv[1:] == ["--isolated"]:
        with TemporaryDirectory() as d:
            pill_recovery(Path(d))
        for cut in ("before", "sent", "receipt", "after"):
            with TemporaryDirectory() as d, target(True) as w:
                verify(Path(d), w, cut)
    elif len(sys.argv) == 6 and sys.argv[1] == "--child":
        window = bind(int(sys.argv[3]), int(sys.argv[4]))
        assert window.klass == CLASS
        interrupt(Path(sys.argv[2]), window, sys.argv[5])
    else:
        raise SystemExit("Use --isolated")
