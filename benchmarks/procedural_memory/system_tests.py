"""Run the Windows product gate, then the PM and OSWorld adapter suites without a live guest."""

import os
from pathlib import Path
import subprocess
import sys

from .offline_tests import Summary

ROOT = Path(__file__).resolve().parents[2]
PM = Path("benchmarks/procedural_memory")
STUDY = Path("benchmarks/decision_studies/osworld-verified")


def main():
    if sys.platform != "win32" or not __debug__:
        raise SystemExit("Use an unoptimized Windows Python with the project dev dependencies.")
    if len(sys.argv) != 1:
        raise SystemExit("Run without arguments. This entry point has no live or cloud mode.")
    os.chdir(ROOT)
    paths = [str(ROOT / name) for name in ("scripts", "src", STUDY)]
    sys.path[:0] = paths
    for name in ("OPENCODE_API_KEY", "OPENCODE_GO_API_KEY", "OSWORLD_VM_SECRET_MOUNTS", "PYTEST_ADDOPTS"):
        os.environ.pop(name, None)
    inherited = os.environ.get("PYTHONPATH")
    if inherited:
        paths.append(inherited)
    os.environ.update(
        PYTHONPATH=os.pathsep.join(paths), PYTEST_DISABLE_PLUGIN_AUTOLOAD="1", PYTHONDONTWRITEBYTECODE="1"
    )
    try:
        import cv2  # noqa: F401
    except ImportError as exc:
        raise SystemExit("OSWorld vision tests require opencv-python-headless in the test environment.") from exc
    print("1/2  Windows memory and adjacent desktop paths", flush=True)
    # Keep the audit hooks of offline_tests confined to its process. The second
    # suite builds and tests a standalone Python ZIP in a temporary directory.
    proc = subprocess.run([sys.executable, "-B", "-m", "benchmarks.procedural_memory.offline_tests"])
    if proc.returncode:
        raise SystemExit(proc.returncode)

    print("2/2  PM archives, isolated controls and OSWorld adapters", flush=True)
    import pytest

    files = [str(p) for folder in (PM, STUDY) for p in sorted(folder.glob("test_*.py"))]
    required = {
        PM / "test_p0_batch.py",
        PM / "test_system_host.py",
        STUDY / "test_verified_adapter.py",
        STUDY / "test_pm_step_receipts.py",
        STUDY / "test_checked_vmware.py",
    }
    if not required.issubset(map(Path, files)):
        raise SystemExit("Incomplete system test checkout")
    totals = Summary()
    status = pytest.main(["-q", "-o", "addopts=", "-p", "no:cacheprovider", "--tb=short", *files], plugins=[totals])
    if status or totals.unexpected or set(totals.passed) != {Path(f).name for f in files}:
        raise SystemExit(1)


if __name__ == "__main__":
    main()
