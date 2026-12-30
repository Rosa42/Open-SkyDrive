"""Offline pytest gate for the Windows memory adapter and the previous desktop path."""

from collections import Counter
import json
import os
from pathlib import Path
import platform
import sys
from unittest.mock import patch
from uuid import uuid4


PREVIOUS = """
scripts/test_desktop_learning.py
scripts/test_desktop_loop.py
scripts/test_desktop_skills.py
scripts/test_desktop_workflow.py
scripts/test_desktop_hybrid.py
scripts/test_app_knowledge.py
scripts/test_recipes.py
scripts/test_adaptive_real_adapter.py
scripts/test_adaptive_runtime.py
scripts/test_adaptive_scenarios.py
scripts/test_adaptive_e2e_offline.py
scripts/test_screen_control.py
scripts/test_composition.py
scripts/test_composition_dynamic.py
scripts/test_composition_planner.py
scripts/test_composition_quality.py
scripts/test_adaptive_broker.py
""".split()


class Summary:
    def __init__(self):
        self.passed = Counter()
        self.extra = 0
        self.unexpected = 0

    def pytest_runtest_logreport(self, report):
        if report.failed or report.skipped:
            self.unexpected += 1
        elif report.when == "call" and report.passed:
            if hasattr(report, "context"):
                self.extra += 1
            else:
                self.passed[Path(report.nodeid.split("::")[0]).name] += 1


def main():
    import pytest
    import win32event

    os.environ["PYTEST_DISABLE_PLUGIN_AUTOLOAD"] = "1"
    files = [str(f) for f in sorted(Path("scripts").glob("test_pm_*.py"))] + PREVIOUS
    bound = []

    def offline(name, args):
        if name == "socket.bind" and args[1] == ("127.0.0.1", 0):
            bound.append(args[0])
        if name == "socket.connect" and any(s.fileno() != -1 and s.getsockname() == args[1] for s in bound):
            return
        if name in ("socket.connect", "subprocess.Popen", "os.system", "os.startfile"):
            raise AssertionError("service and child launches disabled")

    sys.addaudithook(offline)
    # Keep the same mutex semantics without competing for the user's real lock.
    create = win32event.CreateMutex
    namespace = uuid4().hex

    def private(sa, owner, name):
        if name == r"Local\OpenSkyDrive.Foreground.v1":
            name += "." + namespace
        return create(sa, owner, name)

    totals = Summary()
    with patch.object(win32event, "CreateMutex", private):
        status = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider", "--tb=short", *files], plugins=[totals])
    if status != 0 or totals.unexpected or len(totals.passed) != len(files):
        raise SystemExit(1)
    result = dict(
        python=platform.python_version(),
        pytest=pytest.__version__,
        passed=sum(totals.passed.values()),
        subtests=totals.extra,
        unexpected=totals.unexpected,
        files=dict(sorted(totals.passed.items())),
    )
    if len(sys.argv) == 2:
        with Path(sys.argv[1]).open("x", encoding="utf8") as out:
            json.dump(result, out, indent=2)
            out.write("\n")
    print(result["passed"], result["subtests"])


if __name__ == "__main__":
    main()
