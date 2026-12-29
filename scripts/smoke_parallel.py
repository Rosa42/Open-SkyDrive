"""Run paired delays offline, a real Tk + local 4B fixture, or one explicit synthetic cloud request."""

from contextlib import ExitStack
import csv
import json
from pathlib import Path
from statistics import median
import sys
from tempfile import TemporaryDirectory
from threading import Event
import time
from unittest.mock import patch

from composition import parallel
from composition.engine import Runtime
from composition.planner import parse

TASK = "将这段话翻译成英语，导出一份 TXT。原文：我们在上海拍了16张照片。"
ANSWER = {"source": "input", "steps": [3], "outputs": [9]}


def compare(folder, export=None):
    class Fixture:
        def transform(self, source, instruction):
            time.sleep(0.07)
            return "We took 16 photos in Shanghai."

    def cloud(data):
        time.sleep(0.13)
        return ANSWER.copy()

    rt = Runtime(folder / "bench.db", Fixture())
    trials = {True: [], False: []}
    for i in range(30):
        for mode in (bool(i % 2), not bool(i % 2)):
            fence = parallel.Fence()
            res = parallel.plan(
                rt,
                parse(TASK),
                Event(),
                fence=fence,
                stamp=fence.issue(),
                approved=True,
                cloud=cloud,
                parallel=mode,
                require_cloud=True,
            )
            assert res.provider == "cloud"
            trials[mode].append(res)
    if export is not None:
        with export.open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream, lineterminator="\n")
            writer.writerow(["case", "baseline_first_ms", "baseline_ms", "candidate_first_ms", "candidate_ms"])
            for i, (baseline, candidate) in enumerate(zip(trials[False], trials[True], strict=True), 1):
                writer.writerow([i, baseline.first_ms, baseline.total_ms, candidate.first_ms, candidate.total_ms])
    for mode, rows in trials.items():
        print(
            "parallel" if mode else "serial",
            len(rows),
            "first median ms",
            median(r.first_ms for r in rows),
            "total median ms",
            median(r.total_ms for r in rows),
            "p95",
            sorted(r.total_ms for r in rows)[28],
        )
    assert median(r.total_ms for r in trials[True]) < median(r.total_ms for r in trials[False])


def pill(folder, live):
    import local_llama
    from pill_ui import Pill, tk
    from pill_local_ui import HYBRID
    from composition.local import Local
    import composition.panel as panel

    local_llama.ensure_server()
    root = tk.Tk()
    app = Pill(root)
    dest = folder / "one.txt"
    requests = []
    approvals = []
    seen = []
    actual = parallel.remote

    def remote(data):
        assert "上海" not in json.dumps(data, ensure_ascii=False)
        requests.append(data)
        return actual(data) if live else ANSWER.copy()

    def approve(title, body, **kw):
        approvals.append(title)
        if title == "确认端云组合":
            assert "上海" not in body and "TXT" in body
            return len(approvals) > 1
        return title == "确认本机交付" and len(seen) == 1 and body.startswith(seen[0])

    def pump():
        until = time.monotonic() + 90
        while app.busy and time.monotonic() < until:
            root.update()
            time.sleep(0.02)
        assert not app.busy

    try:
        with ExitStack() as stack:
            original = local_llama.DATA
            adapter = Local()
            stack.enter_context(patch.object(panel, "Local", return_value=adapter))
            stack.enter_context(patch.object(parallel, "remote", side_effect=remote))
            stack.enter_context(patch.object(panel.messagebox, "askyesno", side_effect=approve))
            stack.enter_context(
                patch.object(panel.messagebox, "showinfo", side_effect=lambda title, body, **kw: seen.append(body))
            )
            stack.enter_context(patch.object(panel.filedialog, "asksaveasfilename", return_value=str(dest)))
            original_rt = panel.Runtime
            stack.enter_context(
                patch.object(panel, "Runtime", side_effect=lambda _, io: original_rt(folder / "ui.db", io))
            )
            transform = stack.enter_context(patch.object(adapter, "transform", wraps=adapter.transform))
            assert original == local_llama.DATA
            app.local_panel.mode(HYBRID)
            app.layout(True)
            app.entry.insert(0, "协同组合 仅云规划 " + TASK)
            app.run(False)
            pump()
            assert not requests and not transform.called and not seen and not dest.exists()
            start = time.monotonic()
            app.run(False)
            pump()
            assert len(seen) == 1 and "DeepSeek" in seen[0] and not dest.exists(), app.note.get()
            print("verified preview", round((time.monotonic() - start) * 1000), "ms", flush=True)
            app.run(True)
            pump()
            assert len(requests) == 1 and transform.call_count == 1 and dest.exists(), app.note.get()
            text = dest.read_text(encoding="utf8")
            assert "Shanghai" in text and "16" in text and text in seen[0]
            assert "核验一致" in app.note.get()
            print("PASS", "live" if live else "fake remote", text)
    finally:
        root.destroy()


if __name__ == "__main__":
    with TemporaryDirectory() as folder:
        if sys.argv[1:2] == ["--paired"] and len(sys.argv) in (2, 3):
            compare(Path(folder), Path(sys.argv[2]) if len(sys.argv) == 3 else None)
        elif sys.argv[1:] in (["--isolated"], ["--live-synthetic"]):
            pill(Path(folder), sys.argv[1] == "--live-synthetic")
        else:
            raise SystemExit("Use --paired [new.csv] or --isolated offline. Only --live-synthetic contacts DeepSeek.")
