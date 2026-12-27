"""Cross-process checkpoint test. Only acts on the native disposable fixture."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import threading

import win32gui as gui
from screen_control.core import Journal
from screen_control.loop import Controller, parse
from screen_control.scene import View
from screen_control.skills import Library, scope_for
from screen_control.workflow import Flows, compile_plan
from screen_control.windows import ensure_dpi_aware, bind
from smoke_desktop_loop import target, verify, CLASS, TASK


def process(w, path, key, first):
    ensure_dpi_aware()
    if w.klass != CLASS or bind(w.hwnd, w.pid) != w:
        raise RuntimeError("wrong fixture")
    flows = Flows(Library(path / "lib.db"), Journal(path / "actions.db"))
    plan = flows.resume(w, key)
    assert plan.cursor == (0 if first else 2)
    stop = threading.Event()
    view = View(w, "phase").start()

    class Interrupted(Controller):
        def perform(self, step, *args):
            receipt = super().perform(step, *args)
            if first and step.label == "Run":
                # The action is verified. Leave before Flows persists its cursor.
                raise SystemExit(19)
            return receipt

    try:
        view.read(stop, need_ocr=True, timeout=12)
        flows.run(w, plan, ["demo"] if first else [], Interrupted(flows.journal, stop), view, "phase")
    finally:
        view.close()


def check(w, path):
    scope = scope_for(w)
    lib = Library(path / "lib.db")
    flows = Flows(lib, Journal(path / "actions.db"))
    steps = parse(TASK)
    first = lib.publish(scope, "初检", steps[:2])
    second = lib.publish(scope, "后续", steps[2:])
    planned = compile_plan(lib, scope, "规划 初检 然后 后续")
    assert planned.stages == (first, second), planned.title
    print("Qwen plan", planned.title, flush=True)
    plan = compile_plan(lib, scope, "流程 初检 → 等待 Ready → 后续")
    key = flows.create(w, plan)
    for initial in (True, False):
        p = mp.get_context("spawn").Process(target=process, args=(w, path, key, initial))
        p.start()
        p.join(55)
        if p.is_alive():
            p.terminate()
            p.join()
            raise TimeoutError("isolated flow worker")
        assert p.exitcode == (19 if initial else 0), p.exitcode
        if initial:
            assert gui.GetWindowText(w.hwnd) == "Actions 1 0"
            print(
                "Interrupted after Run; stored",
                flows.open(w)[0][1],
                "reconciled",
                flows.resume(w, key).cursor,
                flush=True,
            )
            lib.publish(scope, "后续", parse("点击 NotAvailable 等待出现 Invalid"))
    verify(w)
    assert not flows.open(w)
    assert lib.stats(first)[:2] == lib.stats(second)[:2] == (1, 1)
    print("PASS · recovered in a new process, v1 used, one click per target")


if __name__ == "__main__":
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    if sys.argv[1:] != ["--live-fixture"]:
        raise SystemExit("Use --live-fixture")
    with TemporaryDirectory() as folder, target(True) as w:
        check(w, Path(folder))
