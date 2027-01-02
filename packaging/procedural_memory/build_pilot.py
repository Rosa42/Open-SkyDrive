"""Create the experimental read-only Python core with no host state or platform adapters."""

import argparse
from pathlib import Path
from zipfile import ZIP_DEFLATED, ZipFile, ZipInfo

ROOT = Path(__file__).resolve().parents[2]
MODULES = ("__init__", "symbols", "induction", "dispatch_advisor")


def build(dest):
    files = {"LICENSE": ROOT / "LICENSE"}
    for name in MODULES:
        files[f"skydive_pm_pilot/{name}.py"] = ROOT / "scripts/procedural_memory" / (name + ".py")
    data = {}
    for key, path in files.items():
        if path.is_symlink() or not path.is_file() or not path.resolve().is_relative_to(ROOT):
            raise ValueError("invalid source")
        data[key] = path.read_text(encoding="utf-8").encode("utf-8")
    with ZipFile(dest, "x") as out:
        for key, payload in sorted(data.items()):
            info = ZipInfo(key, date_time=(2027, 1, 1, 0, 0, 0))
            info.create_system = 3
            info.external_attr = 0o100644 << 16
            out.writestr(info, payload, compress_type=ZIP_DEFLATED)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("new_zip", type=Path)
    build(parser.parse_args().new_zip)
