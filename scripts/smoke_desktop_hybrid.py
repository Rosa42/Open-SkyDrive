"""Synthetic Windows task. --cloud-fixture sends only the two fixed test skill names and goal."""

import multiprocessing as mp
import os
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import win32gui as gui
from screen_control.loop import Controller, parse
from screen_control.skills import scope_for
from screen_control.windows import ensure_dpi_aware
from smoke_desktop_loop import target, verify, CLASS, TASK, read_text
from smoke_desktop_learning import wait


def check(root, w, path, live):
    import pill_screen
    from pill_ui import Pill
    from research.cloud import Cloud

    assert w.klass == CLASS
    app = Pill(root)
    clock = {}
    provider = "DeepSeek" if live else "本机 4B"
    original = Cloud.ask
    perform = Controller.perform

    def mark(key):
        clock[key] = time.monotonic()

    async def measured(self, prompt, data, budget):
        if (
            not live
            or data != {"goal": "运行测试 然后 启动演示", "skills": {1: "运行测试", 2: "启动演示"}}
            or "approved" not in clock
        ):
            raise RuntimeError("blocked unexpected payload")
        mark("request")
        try:
            return await original(self, prompt, data, budget)
        finally:
            mark("response")

    def track(self, step, *args):
        mark(step.label + "_start")
        receipt = perform(self, step, *args)
        mark(step.label + "_verified")
        return receipt

    def approve(title, details, **kw):
        if "approved" not in clock:
            assert "OpenCode Go" in details and "运行测试" in details and "启动演示" in details
            mark("approved")
        else:
            mark("review")
            assert gui.GetWindowText(w.hwnd) == "Actions 0 0"
            assert read_text(gui.GetDlgItem(w.hwnd, 10)) == "demo"
            assert "首段已核验" in details and provider in details
            assert "运行测试 v1 → 启动演示 v1" in details
        return True

    with (
        patch.object(pill_screen, "DATA", path / "profile"),
        patch.object(pill_screen.messagebox, "askyesno", side_effect=approve) as confirm,
        patch.object(pill_screen.simpledialog, "askstring", return_value="demo") as params,
        patch.object(Cloud, "ask", measured),
        patch.object(Controller, "perform", track),
    ):
        app.target = (w.hwnd, w.pid)
        app.entry.insert(0, "协同 填写测试 → 运行测试 然后 启动演示")
        app.run(False)
        panel = app.screen
        assert panel and panel.w == w and not panel.record_next.get()
        scope = scope_for(w)
        skills = [
            panel.library.publish(scope, name, [step])
            for name, step in zip(("填写测试", "运行测试", "启动演示"), parse(TASK))
        ]
        try:
            panel.run_button.invoke()
            wait(root, lambda: not panel.busy)
            print("Panel", panel.status.get(), flush=True)
            print("ms", {k: round(1000 * (v - clock["approved"])) for k, v in clock.items()}, flush=True)
            assert provider in panel.status.get() and "已核验 3 步" in panel.status.get()
            assert confirm.call_count == 2 and params.call_count == 1
            assert not panel.pending and not panel.flows.open(w)
            verify(w)
            assert all(panel.library.stats(s)[:2] == (1, 1) for s in skills)
            assert clock["Input_verified"] < clock["review"] < clock["Run_start"]
            if live:
                assert clock["request"] < clock["Input_verified"] and clock["Input_start"] < clock["response"]
            else:
                assert "request" not in clock
            print("PASS · prefix once, approved continuation, independent verification")
        finally:
            panel.close()
            for th in panel.view.workers:
                th.join(5)


if __name__ == "__main__":
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    from pill_ui import tk

    if sys.argv[1:] not in (["--cloud-fixture"], ["--offline-fixture"]):
        raise SystemExit("Use --offline-fixture or --cloud-fixture")
    live = sys.argv[1] == "--cloud-fixture"
    if not live:
        os.environ.pop("OPENCODE_API_KEY", None)
    with TemporaryDirectory() as folder, target(True) as w:
        root = tk.Tk()
        try:
            check(root, w, Path(folder), live)
        finally:
            root.destroy()
