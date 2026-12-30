"""What images were actually delivered to the text reader? No labels or target rows."""

import hashlib
import json
from pathlib import Path
import sys
import cv2
import numpy as np
from reuse import same_text


def read(folder):
    ids = []
    for line in (folder / "trace.jsonl").read_text(encoding="utf-8").splitlines():
        item = json.loads(line)
        if item.get("event") == "text":
            ids.append(int(item["seq"]))
    assert ids and all(a < b for a, b in zip(ids, ids[1:]))
    signals = hashlib.sha256()
    prev = None
    exact = additional = 0
    for seq in ids:
        data = (folder / f"capture-{seq:05d}.jpg").read_bytes()
        signals.update(seq.to_bytes(8, "big") + hashlib.sha256(data).digest())
        img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
        assert img is not None
        if prev is not None:
            if np.array_equal(img, prev):
                exact += 1
            elif same_text(prev, img):
                additional += 1
        prev = img
    return dict(
        folder=folder.name, pairs=len(ids) - 1, identical=exact, additional=additional, digest=signals.hexdigest()
    )


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("delivered.py archive-folder result.json")
    cv2.setNumThreads(1)
    src, dest = map(Path, sys.argv[1:])
    rows = [read(p.parent) for p in sorted(src.glob("*/trace.jsonl"))]
    item = dict(run=json.loads((src / "manifest.json").read_text(encoding="utf-8"))["run_id"], rows=rows)
    if dest.exists():
        assert item == json.loads(dest.read_text(encoding="utf-8"))
    else:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(item, f, indent=2)
            f.write("\n")
    print([(r["folder"], r["pairs"], r["identical"], r["additional"]) for r in rows])
    print([sum(r[k] for r in rows) for k in ("pairs", "identical", "additional")])
