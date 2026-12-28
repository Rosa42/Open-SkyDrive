"""Exercise the Tk entry and real local Qwen. Replace only editor destination and user dialogs."""

from contextlib import ExitStack
from dataclasses import dataclass
import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import time
from unittest.mock import patch

import win32gui as gui
from composition.local import Local
from screen_control.core import Journal, Request
from screen_control.windows import ensure_dpi_aware, native_text, capture
from screen_control.worker import dispatch
from smoke_desktop_loop import target, CLASS


@dataclass(frozen=True)
class Case:
    task: str
    steps: tuple
    editor: bool
    file: bool
    selected: str = ""
    expected: tuple = ()


DEV = (
    Case("写一首关于西湖的诗，放入记事本", (1,), True, False),
    Case("创作一篇有关茶叶的小故事，放到记事本，另建一份 TXT 文件", (1,), True, True),
    Case("将这段话翻译成英文，只预览。原文：明天我们去公园。", (3,), False, False, expected=("park",)),
    Case(
        "将这段话提炼成摘要并翻译为英文，放到记事本，另存一份 TXT。原文：约好明早七点在上海见面。",
        (4, 3),
        True,
        True,
        expected=("Shanghai",),
    ),
    Case("请润色选区里的句子，只预览", (6,), False, False, "八月，花儿都开了。"),
    Case(
        "把选中的文字改写成适合小学生读的故事，放在新的记事本里，别保存。",
        (2,),
        True,
        False,
        "一颗种子在院子里发芽了。",
    ),
)


class Fixture(Local):
    def __init__(self, source, stack, folder):
        super().__init__(source)
        self.stack = stack
        self.folder = folder
        self.page = None
        self.writes = 0

    def open_editor(self, stop):
        assert self.page is None and not stop.is_set()
        self.page = self.stack.enter_context(target(True))
        assert self.page.klass == CLASS
        return self.page

    def insert(self, page, text, stop):
        assert page == self.page and page.klass == CLASS
        assert native_text(gui.GetDlgItem(page.hwnd, 10)) == ""
        self.writes += 1
        req = Request(page, "set", label="Input", text=text)
        db = Journal(self.folder / "actions.db")
        return dispatch(db.path, req, capture(page, "test", 1, False), "test", None, stop)


def one(app, case, folder, *, prefix="组合 ", filename="result.txt"):
    import composition.panel as panel
    from pill_local_ui import messagebox
    from composition.planner import propose

    with ExitStack() as stack:
        source = None
        if case.selected:
            source = stack.enter_context(target(True, rich=True))
            h = gui.GetDlgItem(source.hwnd, 10)
            gui.SendMessage(h, 12, 0, "XX" + case.selected + "YY")
            gui.SendMessage(h, 177, 2, 2 + len(case.selected))
        app.target = (source.hwnd, source.pid) if source else None
        written = folder / filename
        replay = prefix.startswith("回放组合 ")
        adapter = Fixture(source, stack, folder)
        plans = []
        preview = []

        def read_plan(request):
            assert not replay, "unexpected replanning"
            answer = propose(request)
            plans.append(answer)
            return answer

        def show(title, body, **kwargs):
            assert title == "本机组合 · 预览"
            preview.append(body)

        def accept(title, body, **kwargs):
            if title == "确认读取选区":
                return bool(source) and f"PID {source.pid}" in body
            return (
                title == "确认本机交付"
                and len(preview) == 1
                and body.startswith(preview[0])
                and case.editor
                and (not case.file or str(written) in body)
            )

        start = time.monotonic()

        def pump():
            while app.busy and time.monotonic() - start < 200:
                app.root.update()
                time.sleep(0.02)
            assert not app.busy, "timeout"

        # Isolate the runtime ledger without changing the server's credentials.
        stack.enter_context(patch.object(panel.local_llama, "DATA", folder))
        stack.enter_context(patch.object(panel.local_llama, "prepare", lambda: None))

        def bind(window):
            assert window == source
            return adapter

        stack.enter_context(patch.object(panel, "Local", side_effect=bind))
        stack.enter_context(patch.object(panel, "propose", side_effect=read_plan))
        stack.enter_context(patch("local_guides.plan", side_effect=AssertionError("legacy plan")))
        stack.enter_context(patch("notepad_story.compose", side_effect=AssertionError("legacy story")))
        stack.enter_context(patch.object(messagebox, "showinfo", side_effect=show))
        stack.enter_context(patch.object(messagebox, "askyesno", side_effect=accept))
        chooser = stack.enter_context(patch.object(panel.filedialog, "asksaveasfilename", return_value=str(written)))
        app.clear()
        app.entry.insert(0, prefix + case.task)
        app.run(False if case.editor else True)
        pump()
        assert len(plans) == int(not replay) and len(preview) == 1, (plans, app.note.get())
        steps = app.local_panel.preview[2].preview.graph.steps if replay else tuple(plans[0]["steps"])
        assert steps == case.steps, plans
        assert adapter.page is None and not written.exists()
        text = preview[0].split("\n\n", 1)[1]
        if case.editor:
            app.run(True)
            pump()
            assert "全文核验一致" in app.note.get(), app.note.get()
            assert adapter.writes == 1 and native_text(gui.GetDlgItem(adapter.page.hwnd, 10)) == text
        assert chooser.call_count == int(case.file) and written.exists() == case.file
        if case.file:
            assert written.read_text(encoding="utf8") == text
        if source:
            assert native_text(h) == "XX" + case.selected + "YY"
        assert len(plans) == int(not replay) and all(s.lower() in text.lower() for s in case.expected), text
        return list(steps), text, round(time.monotonic() - start, 2)


def run(cases):
    from pill_ui import Pill, tk
    import local_llama

    local_llama.ensure_server()
    root = tk.Tk()
    app = Pill(root)
    app.layout(True)
    root.update()
    passed = 0
    try:
        for i, case in enumerate(cases, 1):
            with TemporaryDirectory() as temp:
                try:
                    steps, text, elapsed = one(app, case, Path(temp))
                    print(i, "PASS", steps, elapsed, "s", text, flush=True)
                    passed += 1
                except Exception as exc:
                    print(i, "FAILED", type(exc).__name__, str(exc)[:200], flush=True)
        print("Verified", passed, "of", len(cases))
        return passed
    finally:
        root.destroy()


if __name__ == "__main__":
    if sys.argv[1:] != ["--development"]:
        raise SystemExit("Use --development for six synthetic cases")
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    sys.exit(int(run(DEV) != len(DEV)))
