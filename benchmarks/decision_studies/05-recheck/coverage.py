"""Offline opportunity counts only. No game logic or trace metadata enter same_text."""

from hashlib import sha256
import json
from math import ceil
from pathlib import Path
import sys
from time import perf_counter_ns

import cv2
import numpy as np
from reuse import same_text


def sample(folder):
    files = sorted(folder.glob("capture-*.jpg"))
    count = 128
    assert len(files) >= 2 * count
    pairs = [int((i + 0.5) * len(files) / count) - 1 for i in range(count)]
    assert len(set(pairs + [p + 1 for p in pairs])) == count * 2
    digest = sha256()
    eq = translated = 0
    spent = []
    for i in pairs:
        left, right = files[i : i + 2]
        assert int(left.stem.split("-")[-1]) + 1 == int(right.stem.split("-")[-1])
        data = [p.read_bytes() for p in (left, right)]
        for d in data:
            digest.update(sha256(d).digest())
        a, b = [cv2.imdecode(np.frombuffer(d, dtype=np.uint8), cv2.IMREAD_COLOR) for d in data]
        assert a.shape == b.shape
        start = perf_counter_ns()
        ok = same_text(a, b)
        spent.append(perf_counter_ns() - start)
        if np.array_equal(a, b):
            assert ok
            eq += 1
        elif ok:
            translated += 1
    return dict(
        folder=folder.name,
        frames=len(files),
        pairs=count,
        identical=eq,
        additional=translated,
        digest=digest.hexdigest(),
        duration=spent,
    )


def main(root, dest):
    cv2.setNumThreads(1)
    rows = [sample(f) for f in sorted(root.iterdir()) if f.is_dir() and any(f.glob("capture-*.jpg"))]
    times = sorted(t for row in rows for t in row.pop("duration"))
    data = dict(
        run=json.loads((root / "manifest.json").read_text(encoding="utf-8"))["run_id"],
        rows=rows,
        p50_p95_ms=[round(times[ceil(len(times) * p) - 1] / 1e6, 3) for p in (0.5, 0.95)],
    )
    if dest.exists():
        old = json.loads(dest.read_text(encoding="utf-8"))
        assert old["run"] == data["run"] and old["rows"] == rows
    else:
        with dest.open("x", encoding="utf-8", newline="\n") as f:
            json.dump(data, f, indent=2)
            f.write("\n")
    print([(r["folder"], r["identical"], r["additional"]) for r in rows], data["p50_p95_ms"])


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3:
        raise SystemExit("coverage.py archive-folder result.json")
    main(*map(Path, sys.argv[1:]))
