"""Reproducible source kit. Only reviewed code and docs cross the project boundary."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
SOURCE = ROOT / "scripts" / "procedural_memory"
CORE = (
    "__init__",
    "symbols",
    "contract",
    "trace",
    "mining",
    "ranking",
    "catalog",
    "release",
    "selection",
    "advice",
    "focus_memory",
)
ADAPTERS = ("freefall_bridge", "private", "__main__", "effects", "windows_source")


def build(output: Path):
    paths = {f"skydive_pm/{name}.py": SOURCE / f"{name}.py" for name in CORE + ADAPTERS}
    paths["LICENSE"] = ROOT / "LICENSE"
    for name in ("README.md", "check_core.py", "check_freefall.py", "pyproject.toml", "components.svg"):
        paths[name] = HERE / name
    payload = {}
    for name, path in paths.items():
        if path.is_symlink() or not path.is_file():
            raise ValueError(f"missing or linked source: {name}")
        payload[name] = path.read_text(encoding="utf-8").encode("utf-8")
    output.parent.mkdir(parents=True, exist_ok=True)
    with ZipFile(output, "x") as archive:
        for name, data in sorted(payload.items()):
            info = ZipInfo(name, date_time=(2026, 1, 1, 0, 0, 0))
            info.compress_type = ZIP_DEFLATED
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            archive.writestr(info, data)
    return len(payload)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("output", type=Path, help="New .zip path, never an existing file")
    args = parser.parse_args()
    print(build(args.output), "files written")
