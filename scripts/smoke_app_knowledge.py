"""Exercise the real local 4B with temporary skills or an isolated native UIA fixture."""

import multiprocessing
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

from screen_control import knowledge, workflow
from screen_control.loop import Step
from screen_control.skills import Library
from screen_control.windows import ensure_dpi_aware
from smoke_desktop_loop import target, read_text, CLASS
import win32gui as gui

PLANS = (
    ("msedge.exe/chrome_widgetwin_1", "输入网址", "填写地址栏"),
    ("notepad.exe/notepad", "保存文件", "另存为"),
    ("codex.exe/chrome_widgetwin_1", "等待任务完成", "检查结果"),
    ("explorer.exe/cabinetwclass", "按名称找文件夹", "定位目录"),
)


def plan(folder):
    lib = Library(folder / "skills.db")
    for scope, goal, expected in PLANS:
        for name in (expected, "核对文档", "更新预览"):
            lib.publish(scope, name, (Step("set", "Input", "demo"),))
        base = workflow.shortlist(lib, scope, goal)
        expanded = workflow.shortlist(lib, scope, goal, expand=True)
        chosen = workflow.compile_plan(lib, scope, "规划 " + goal)
        names = [s.name for s in chosen.stages]
        print(knowledge.profile(scope), goal, list(base), "->", list(expanded), "4B", names, flush=True)
        assert names == [expected]
    scope = PLANS[0][0]
    for name in ("新建标签页", "检查下载", "查找文本"):
        lib.publish(scope, name, (Step("set", "Input", "demo"),))
    for goal, expected in (
        ("先开新标签页然后输入网址", ["新建标签页", "填写地址栏"]),
        ("输入网址之后检查下载", ["填写地址栏", "检查下载"]),
        ("开个新标签，再输入网址", ["新建标签页", "填写地址栏"]),
    ):
        base = workflow.shortlist(lib, scope, goal)
        expanded = workflow.shortlist(lib, scope, goal, expand=True)
        chosen = workflow.compile_plan(lib, scope, "规划 " + goal)
        names = [s.name for s in chosen.stages]
        print("browser", goal, list(base), "->", list(expanded), "4B", names, flush=True)
        assert names == expected


def exercise(folder, w):
    from pill_ui import Pill, tk
    import pill_screen

    root = tk.Tk()
    app = Pill(root)
    question = []
    assert w.klass == CLASS

    def approve(title, body, **kwargs):
        question.append(body)
        return (
            title == "确认自主操作"
            and f"PID {w.pid}" in body
            and "@输入框 → UIA「Input」" in body
            and "本机交互提示" in body
            and len(question) == 2
        )

    try:
        with (
            patch.object(pill_screen, "DATA", folder / "profile"),
            patch.object(pill_screen.messagebox, "askyesno", side_effect=approve),
            patch.object(pill_screen.messagebox, "showinfo") as info,
        ):
            app.target = (w.hwnd, w.pid)
            app.entry.insert(0, "自主 填写 @输入框 为 sample42")
            app.run(False)
            panel = app.screen
            assert panel.w == w
            panel.knowledge_button.invoke()
            assert "@输入框" in info.call_args.args[1] and "sample42" not in info.call_args.args[1]
            for i in range(2):
                panel.run_button.invoke()
                deadline = time.monotonic() + 40
                while time.monotonic() < deadline and panel.busy:
                    root.update()
                    time.sleep(0.015)
                print(panel.status.get(), flush=True)
                assert not panel.busy and not panel.pending and len(question) == i + 1
                assert read_text(gui.GetDlgItem(w.hwnd, 10)) == ("sample42" if i else "")
                if i:
                    assert "已核验 1 步" in panel.status.get()
                else:
                    assert "已取消" in panel.status.get()
            panel.close()
            for th in panel.view.workers:
                th.join(5)
                assert not th.is_alive()
    finally:
        root.destroy()


if __name__ == "__main__":
    multiprocessing.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    with TemporaryDirectory() as folder:
        if sys.argv[1:] == ["--planner"]:
            plan(Path(folder))
        elif sys.argv[1:] == ["--isolated"]:
            with target(True) as w:
                exercise(Path(folder), w)
        else:
            raise SystemExit("Use --planner (temporary skills) or --isolated (requires foreground).")
