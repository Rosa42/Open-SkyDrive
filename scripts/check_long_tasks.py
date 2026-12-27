"""Offline Windows regression suite. Pass --full to include neighboring tests."""

from __future__ import annotations

import argparse
from importlib.util import find_spec
import os
from pathlib import Path
import shutil
import subprocess
import sys
import sysconfig

ROOT = Path(__file__).resolve().parents[1]
REPAIR = "tests/test_repair_workflow.py"
QUICK = [
    REPAIR,
    "scripts/test_research_flow.py",
    "scripts/test_pill_trace.py",
    "tests/test_windows_input.py::test_one_return_across_chunk_boundary",
    "tests/test_e2e_real.py::test_failed_part_does_not_excuse_unverified_success",
    "tests/test_e2e_real.py::test_failed_part_in_chinese_does_not_excuse_the_previous_step",
    "tests/test_e2e_real.py::test_strict_counts_separate_incomplete_reports_and_unknown_results",
]
FULL = [
    REPAIR,
    "tests/test_windows_input.py",
    "tests/test_e2e_real.py",
    "tests/test_routine_capture.py",
    "scripts/test_pill_trace.py",
    "scripts/test_local_guides.py",
    "scripts/test_pill_browser.py",
    "scripts/test_research.py",
    "scripts/test_research_flow.py",
]


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__)
    mode = parser.add_mutually_exclusive_group()
    mode.add_argument("--repair", action="store_true", help="only the repair workflow")
    mode.add_argument("--full", action="store_true", help="include adjacent regression files")
    parser.add_argument("-k", help="pytest selection expression")
    parser.add_argument("--list", action="store_true", help="list matching cases without running them")
    parser.add_argument("--junitxml", type=Path, help="save test results as JUnit XML")
    args = parser.parse_args()
    if not args.repair and sys.platform != "win32":
        parser.error("The pill tests require Windows. Use --repair for the portable workflow.")
    tests = [REPAIR] if args.repair else FULL if args.full else QUICK
    paths = [ROOT / "src", ROOT / "scripts"]
    command = [sys.executable]
    if not find_spec("pytest"):
        # This PC has a runtime-only venv. Use the cached test runner in a
        # separate environment without installing anything into the pill.
        uv = shutil.which("uv")
        if not uv:
            parser.error("Install the dev extra to run pytest.")
        paths.append(Path(sysconfig.get_path("purelib")))
        command = [
            uv,
            "run",
            "--offline",
            "--no-project",
            "--isolated",
            "--python",
            sys.executable,
            "--with",
            "pytest==9.2.0",
            "python",
        ]
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUTF8="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
    )
    options = ["-m", "pytest", "-p", "no:cacheprovider", "--tb=short", "-rs", *tests]
    if args.k:
        options.extend(["-k", args.k])
    if args.list:
        options.append("--collect-only")
    if args.junitxml:
        options.extend(["--junitxml", str(args.junitxml.resolve())])
    return subprocess.run(command + options, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
