"""Test only the fixed local story request. --live-notepad leaves a real, unsaved document open."""

import multiprocessing as mp
from pathlib import Path
import sys
import time
from unittest.mock import patch

import notepad_story as story


def run(live):
    from screen_control.windows import ensure_dpi_aware, native_text

    ensure_dpi_aware()
    import win32gui as gui
    from pill_ui import Pill, tk
    from pill_local_ui import messagebox

    before = story.editors()
    root = tk.Tk()
    app = Pill(root)
    start = time.monotonic()
    plans = []

    def preview(title, body, **kwargs):
        plans.append(body)

    def authorize(title, body, **kwargs):
        if (
            not live
            or title != "确认本机写作"
            or app.entry.get() != story.TASK
            or len(plans) != 1
            or not body.startswith(plans[0] + "\n\n")
            or story.editors() != before
        ):
            return False
        return True

    def pump():
        while app.busy and time.monotonic() - start < 205:
            root.update()
            time.sleep(0.02)
        assert not app.busy, "pill timeout"
        print(round(time.monotonic() - start, 2), "s", app.note.get(), flush=True)

    try:
        with (
            patch.object(messagebox, "showinfo", side_effect=preview) as shown,
            patch.object(messagebox, "askyesno", side_effect=authorize) as confirmation,
            patch.object(story, "compose", wraps=story.compose) as model,
        ):
            app.layout(True)
            app.entry.insert(0, story.TASK)
            root.update()
            app.run(False)
            pump()
            assert shown.call_count == model.call_count == 1 and app.local_panel.preview
            draft = app.local_panel.preview[2][0]
            assert isinstance(draft, story.Draft) and plans == [draft.preview()]
            assert story.editors() == before and not confirmation.called
            print("Preview", len(draft.text), "chars", flush=True)
            if not live:
                return
            app.run(True)
            pump()
            after = story.editors()
            print("Editor handles before", before, "after", after, "foreground", gui.GetForegroundWindow(), flush=True)
            assert "全文核验一致" in app.note.get(), app.note.get()
            top, edit = story.new_editor(before, after)
            assert (top, edit) not in before
            assert model.call_count == confirmation.call_count == 1
            assert gui.IsWindowVisible(edit) and native_text(edit) == draft.text
            print("PASS · actual Windows Notepad matches local Qwen preview. No save requested.")
            print(draft.text, flush=True)
    finally:
        root.destroy()


if __name__ == "__main__":
    if sys.argv[1:] not in (["--preview-only"], ["--live-notepad"]):
        raise SystemExit("Use --preview-only or --live-notepad (opens and writes a new Notepad document)")
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    run(sys.argv[1] == "--live-notepad")
