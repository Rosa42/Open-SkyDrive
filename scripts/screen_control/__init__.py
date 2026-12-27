"""Local, window-scoped desktop control. No ambient capture on import."""

from pathlib import Path
import sys

_source = str(Path(__file__).resolve().parents[2] / "src")
if _source not in sys.path:
    sys.path.insert(0, _source)
