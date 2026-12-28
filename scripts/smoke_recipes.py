"""Tk + Qwen, two sets of isolated Win32 source/editor windows and synthetic material."""

import multiprocessing as mp
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest.mock import patch
import sys

from composition import panel
from composition.engine import Runtime
from composition.recipes import Store
from smoke_composition_planner import Case, one, ensure_dpi_aware


def run():
    from pill_ui import Pill, tk
    import local_llama

    local_llama.ensure_server()
    root = tk.Tk()
    try:
        app = Pill(root)
        app.layout(True)
        root.update()
        with TemporaryDirectory() as tmp:
            folder = Path(tmp)
            task = "将选区翻译为英文，放进新记事本，导出一份 TXT。"

            def case(place, token):
                return Case(task, (3,), True, True, f"我们明天去{place}。", (token,))

            first = one(app, case("上海", "Shanghai"), folder, prefix="记录组合 ", filename="one.txt")
            print("record", first, flush=True)
            store = Store(Runtime(folder / "composition.db", None))
            assert len(store.drafts()) == 1 and not store.search(), app.note.get()
            with (
                patch.object(local_llama, "DATA", folder),
                patch.object(local_llama, "prepare", lambda: None),
                patch.object(panel.simpledialog, "askinteger", return_value=1),
                patch.object(panel.simpledialog, "askstring", return_value="选区译稿"),
                patch.object(
                    panel.messagebox,
                    "askyesno",
                    side_effect=lambda title, text, **kw: title == "确认发布到本机" and "新授权选区" in text,
                ),
            ):
                app.clear()
                app.entry.insert(0, "审核组合")
                app.run(True)
            assert store.search() == ["选区译稿"], app.note.get()
            second = one(app, case("北京", "Beijing"), folder, prefix="回放组合 选区译稿 ", filename="two.txt")
            print("replay", second, flush=True)
            assert (folder / "one.txt").read_text("utf8") == first[1] and "Shanghai" not in second[1]
            stats = store.stats("选区译稿")
            assert stats["calls"] == 1 and stats["success_rate"] == 1
            print("PASS", stats)
    finally:
        root.destroy()


if __name__ == "__main__":
    if sys.argv[1:] != ["--isolated"]:
        raise SystemExit("Use --isolated for synthetic Win32 fixtures")
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    run()
