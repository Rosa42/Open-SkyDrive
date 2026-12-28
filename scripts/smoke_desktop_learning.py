"""Learn in the real Tk panel and replay in a fresh fixture. No real user task."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from screen_control.skills import scope_for
from screen_control.windows import ensure_dpi_aware
from smoke_desktop_loop import target, verify, CLASS, TASK


def wait(root, check):
    deadline = time.monotonic() + 55
    while not check() and time.monotonic() < deadline:
        root.update()
        time.sleep(0.02)
    assert check(), "Timed out"


def check(root, path):
    import pill_screen
    from pill_ui import Pill

    app = Pill(root)
    with (
        patch.object(pill_screen, "DATA", path / "profile"),
        patch.object(pill_screen.messagebox, "askyesno", return_value=True) as approve,
        patch.object(pill_screen.messagebox, "askyesnocancel", return_value=True) as review,
        patch.object(pill_screen.simpledialog, "askstring", side_effect=["本机操作样例", "demo"]),
    ):
        for replay in (False, True):
            with target(True) as w:
                assert w.klass == CLASS
                app.target = (w.hwnd, w.pid)
                app.entry.delete(0, "end")
                app.entry.insert(0, "运行技能 本机操作样例" if replay else "自主 " + TASK)
                app.run(False)
                panel = app.screen
                scope = scope_for(w)
                assert panel.w == w and not panel.record_next.get()
                panel.record_next.set(not replay)
                panel.run_button.invoke()
                wait(root, lambda p=panel: not p.busy)
                print(panel.status.get(), flush=True)
                verify(w)
                assert not panel.pending and not panel.record_next.get()
                if not replay:
                    assert "轨迹已保存" in panel.status.get()
                    wait(root, lambda p=panel, s=scope: p.trails.drafts(s))
                    (draft,) = panel.trails.drafts(scope)
                    assert not panel.library.active(scope) and draft.name != "待命名"
                    print("4B draft", draft.name, draft.count, flush=True)
                    panel.review_draft(draft)
                    assert not panel.trails.drafts(scope)
                for db in (panel.trails, panel.library):
                    assert b"demo" not in db.path.read_bytes()
                skill = panel.library.resolve(scope, "本机操作样例")
                assert panel.library.stats(skill)[:2] == ((1, 1) if replay else (0, None))
                panel.close()
                for th in panel.view.workers:
                    th.join(5)
                    assert not th.is_alive()
        assert approve.call_count == 2 and review.call_count == 1
        print("PASS · two independent windows, reviewed template, fresh argument, verified replay")


if __name__ == "__main__":
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    from pill_ui import tk

    if sys.argv[1:] != ["--live-fixture"]:
        raise SystemExit("Use --live-fixture")
    with TemporaryDirectory() as folder:
        root = tk.Tk()
        try:
            check(root, Path(folder))
        finally:
            root.destroy()
