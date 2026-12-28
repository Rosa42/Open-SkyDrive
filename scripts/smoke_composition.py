"""Hand-authored dataflow. --live-notepad opens one fresh unsaved page and writes a temporary TXT."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

from composition.engine import Graph, Node, Scope, Runtime
from composition.local import Local


def selection():
    import win32gui as gui
    from smoke_desktop_loop import target
    from screen_control.core import Refused

    with target(True, rich=True) as w:
        h = gui.GetDlgItem(w.hwnd, 10)
        gui.SendMessage(h, 12, 0, "One two three")
        gui.SendMessage(h, 177, 4, 7)
        local = Local(w)
        read = local.select()
        assert read[-1] == "two" and read == local.select()
        gui.SendMessage(h, 177, 0, 0)
        try:
            local.select()
        except Refused:
            print("PASS · isolated UIA selection read twice, empty selection rejected")
        else:
            raise AssertionError("empty selection accepted")


def live(folder):
    from screen_control.windows import native_text
    import notepad_story
    from local_llama import prepare

    prepare()
    graph = Graph(
        Scope("original", frozenset({"editor", "file"})),
        (
            Node("story", "text.generate", instruction="用约80个汉字写一段关于小松鼠和雨伞的温暖故事。"),
            Node("page", "editor.open_new"),
            Node("write", "editor.insert", ("page", "story")),
            Node("copy", "file.create_text", ("story",)),
        ),
        "story",
    )
    local = Local()
    runtime = Runtime(folder / "runs.db", local)
    stop = Event()
    path = folder / "copy.txt"
    before = notepad_story.editors()
    with patch.object(local, "create", wraps=local.create) as model:
        preview = runtime.preview(graph, stop)
        assert model.call_count == 1 and not path.exists() and notepad_story.editors() == before
        states = runtime.deliver(preview, stop, approved=True, path=path)
        assert model.call_count == 1 and len(states) == 4 and set(states.values()) == {"verified"}
    _, handle = notepad_story.new_editor(before, notepad_story.editors())
    assert native_text(handle) == preview.text == path.read_text(encoding="utf-8")
    print("PASS · generated once; editor and file both match", len(preview.text), "chars", states)


if __name__ == "__main__":
    from screen_control.windows import ensure_dpi_aware

    ensure_dpi_aware()
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    if sys.argv[1:] == ["--selection-fixture"]:
        selection()
    elif sys.argv[1:] == ["--live-notepad"]:
        with TemporaryDirectory() as folder:
            live(Path(folder))
    else:
        raise SystemExit("Use --selection-fixture or --live-notepad")
