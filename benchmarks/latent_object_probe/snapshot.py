"""Optional local replay bundle. Copy only the referenced Arena frames and capture manifests."""

import argparse
import hashlib
import json
import os
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
DATA = Path(os.environ.get("SPATIAL_FRAMES", Path(os.environ["TEMP"]) / "sky-arena-study-1229/train"))
LEVEL = Path(os.environ.get("PENGUIN_FRAMES", ROOT / ".scratch/arena-edge/penguin-study/refined"))


def files():
    labels = json.loads((HERE.parent / "sonic_spatial/evaluation/labels.json").read_bytes())
    for task, rows in labels.items():
        indices = {int(Path(row["file"]).stem) for row in rows}
        if task == "A1":
            indices.update([0, 235], range(282, 297), range(330, 367), range(405, 420))
        if task == "A2":
            indices.add(230)
        if task == "E3":
            indices.update(range(225, 279), range(325, 366))
        src = DATA / task
        if task in ("A1", "E3"):
            yield src / "frames.json", Path("train", task, "frames.json")
        for i in sorted(indices):
            p = src / f"{i:05d}.jpg"
            yield p, Path("train", task, p.name)
    for i in (0, 477, 523):
        p = LEVEL / f"before-{i:04d}.jpg"
        yield p, Path("refined", p.name)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("output", type=Path)
    args = ap.parse_args()
    manifest = {}
    for file, rel in files():
        buf = file.read_bytes()
        dest = args.output / rel
        dest.parent.mkdir(parents=True, exist_ok=True)
        if not dest.exists():
            with dest.open("xb") as fp:
                fp.write(buf)
        if dest.read_bytes() != buf:
            raise ValueError(f"Foreign file exists at {dest}")
        manifest[rel.as_posix()] = hashlib.sha256(buf).hexdigest()
    print(json.dumps(manifest, indent=2))


if __name__ == "__main__":
    main()
