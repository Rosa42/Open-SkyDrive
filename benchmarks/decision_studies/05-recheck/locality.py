"""Candidate opportunity audit, not an OCR verifier. Use only previous boxes for selection."""

from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import sys
import cv2
import numpy as np


def regions(before, after, boxes):
    height, width = before.shape[:2]
    for box in boxes:
        if not box:
            continue
        x, y, r, b = box
        if not (0 <= x < r <= width and 0 <= y < b <= height):
            continue
        pad = b - y
        rect = np.s_[max(0, y - pad) : min(height, b + pad), max(0, x - pad) : min(width, r + pad)]
        yield (tuple(box), np.array_equal(before[rect], after[rect]))


def analyze(folder):
    prev = prior = None
    totals = Counter()
    digest = sha256()
    for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        row = json.loads(line)
        if row.get("event") != "text":
            continue
        data = (folder / f"capture-{row['seq']:05d}.jpg").read_bytes()
        digest.update(sha256(data).digest())
        digest.update(json.dumps(row["boxes"], separators=(",", ":")).encode())
        image = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        if prev is not None:
            totals["pairs"] += 1
            if not np.array_equal(prev, image):
                totals["changed"] += 1
                mask = dict(regions(prev, image, prior))
                if mask:
                    totals["has_box"] += 1
                    totals["any_stable"] += any(mask.values())
                    totals["all_stable"] += all(mask.values())
                    totals["partial"] += any(mask.values()) and not all(mask.values())
                    totals["stable_boxes"] += sum(mask.values())
                    totals["prior_boxes"] += len(mask)
                    # Later detections are diagnostics only, not access for the gate.
                    detections = {tuple(b) for b in row["boxes"] if b}
                    totals["not_redetected_exactly"] += sum(s and b not in detections for b, s in mask.items())
                    totals["different_box_set_despite_all"] += all(mask.values()) and detections != set(mask)
        prev = image
        prior = row["boxes"]
    return dict(folder=folder.name, digest=digest.hexdigest(), **totals)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("locality.py archive-folder result.json")
    cv2.setNumThreads(1)
    src, dest = map(Path, sys.argv[1:])
    rows = [analyze(p.parent) for p in sorted(src.glob("*/trace.jsonl"))]
    obj = dict(run=json.loads((src / "manifest.json").read_text(encoding="utf-8"))["run_id"], rows=rows)
    if dest.exists():
        assert json.loads(dest.read_text(encoding="utf-8")) == obj
    else:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(obj, f, indent=2)
            f.write("\n")
    for r in rows:
        print(
            r["folder"],
            r.get("has_box", 0),
            r.get("any_stable", 0),
            r.get("all_stable", 0),
            r.get("different_box_set_despite_all", 0),
        )
