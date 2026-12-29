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
REPAIR = ["tests/test_repair_workflow.py", "tests/test_repair_pilot.py", "tests/test_acceptance12.py"]
ADAPTIVE = [
    "scripts/test_adaptive_broker.py",
    "scripts/test_adaptive_runtime.py",
    "scripts/test_adaptive_scenarios.py",
    "scripts/test_adaptive_e2e_offline.py",
    "scripts/test_adaptive_real_adapter.py",
]
QUICK = [
    *REPAIR,
    *ADAPTIVE,
    "scripts/test_recipes.py",
    "scripts/test_acceptance11.py",
    "scripts/test_acceptance10.py",
    "scripts/test_parallel_composition.py",
    "scripts/test_composition_dynamic.py",
    "scripts/test_acceptance09.py",
    "scripts/test_app_knowledge.py",
    "scripts/test_composition_quality.py",
    "scripts/test_composition_planner.py",
    "scripts/test_composition.py",
    "scripts/test_notepad_story.py",
    "scripts/test_desktop_hybrid.py",
    "scripts/test_desktop_learning.py",
    "scripts/test_desktop_workflow.py",
    "scripts/test_desktop_skills.py",
    "scripts/test_desktop_loop.py",
    "scripts/test_guide_index.py",
    "scripts/test_screen_control.py",
    "scripts/test_research_flow.py",
    "scripts/test_pill_trace.py",
    "tests/test_windows_input.py::test_one_return_across_chunk_boundary",
    "tests/test_e2e_real.py::test_failed_part_does_not_excuse_unverified_success",
    "tests/test_e2e_real.py::test_failed_part_in_chinese_does_not_excuse_the_previous_step",
    "tests/test_e2e_real.py::test_strict_counts_separate_incomplete_reports_and_unknown_results",
]
FULL = [
    *REPAIR,
    *ADAPTIVE,
    "scripts/test_recipes.py",
    "scripts/test_acceptance11.py",
    "scripts/test_acceptance10.py",
    "scripts/test_parallel_composition.py",
    "scripts/test_composition_dynamic.py",
    "scripts/test_acceptance09.py",
    "scripts/test_app_knowledge.py",
    "scripts/test_workstation_assets.py",
    "scripts/test_composition_quality.py",
    "scripts/test_composition_planner.py",
    "scripts/test_composition.py",
    "scripts/test_notepad_story.py",
    "scripts/test_desktop_hybrid.py",
    "scripts/test_desktop_learning.py",
    "scripts/test_desktop_workflow.py",
    "scripts/test_desktop_skills.py",
    "scripts/test_desktop_loop.py",
    "scripts/test_observer.py",
    "scripts/test_guide_index.py",
    "scripts/test_screen_control.py",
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
    tests = REPAIR if args.repair else FULL if args.full else QUICK
    paths = [ROOT / "src", ROOT / "scripts"]
    command = [sys.executable]
    if not find_spec("pytest"):
        # This PC has a runtime-only venv. Use the cached test runner in a
        # separate environment without installing anything into the pill.
        uv = shutil.which("uv")
        if not uv:
            parser.error("Install the dev extra to run pytest.")
        # A bare PYTHONPATH entry would skip pywin32.pth and its DLL bootstrap.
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
            "-c",
            "import site,sys,runpy; site.addsitedir(sys.argv.pop(1)); runpy.run_module('pytest', run_name='__main__')",
            sysconfig.get_path("purelib"),
        ]
    env = dict(
        os.environ, PYTHONPATH=os.pathsep.join(map(str, paths)), PYTHONUTF8="1", PYTEST_DISABLE_PLUGIN_AUTOLOAD="1"
    )
    options = ["-p", "no:cacheprovider", "--tb=short", "-rs", *tests]
    if len(command)==1:
        options[:0] = ["-m", "pytest"]
    if args.k:
        options.extend(["-k", args.k])
    if args.list:
        options.append("--collect-only")
    if args.junitxml:
        options.extend(["--junitxml", str(args.junitxml.resolve())])
    return subprocess.run(command + options, cwd=ROOT, env=env, check=False).returncode


if __name__ == "__main__":
    sys.exit(main())
