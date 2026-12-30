"""Replay first displacements after a hold. No browser, model or scorer.

Uses only archived public observations. Flow is an agreement check on
visible peripheral features, not an independent annotation of identity.
"""

import argparse
from collections import Counter
import json
from pathlib import Path
from time import perf_counter

import cv2 as cv
import numpy as np

from freefall.perception.occlusion import Tracker
from freefall.perception.regions_fast import discover


def flow(before, after, box):
    first = cv.cvtColor(before, cv.COLOR_BGR2GRAY)
    second = cv.cvtColor(after, cv.COLOR_BGR2GRAY)
    l, u, r, d = box
    h = d - u
    xpad, ypad, inner = round(h / 3), round(h * 0.04), round(h / 10)
    mask = np.zeros_like(first)
    mask[max(0, u - ypad) : d + ypad, max(0, l - xpad) : r + xpad] = 255
    mask[u + inner : d - inner, l + inner // 2 : r - inner // 2] = 0
    points = cv.goodFeaturesToTrack(first, 60, 0.01, 7, mask=mask)
    if points is None:
        return None
    options = dict(winSize=(13, 13), maxLevel=3)
    new, ok, err = cv.calcOpticalFlowPyrLK(first, second, points, None, **options)
    back, valid, _ = cv.calcOpticalFlowPyrLK(second, first, new, None, **options)
    keep = ((ok > 0) & (valid > 0) & (err < 12) & (np.linalg.norm(back - points, axis=2) < 1.2)).ravel()
    if keep.sum() < 3:
        return None
    return np.median((new - points).reshape((-1, 2))[keep], axis=0)


def diagnostic(folder, *, gap=100):
    events = [json.loads(line) for line in (folder / "trace.jsonl").read_text("utf8").splitlines()]
    sent = {e["seq"] for e in events if e["event"] == "sent" and e["op"] == "follow"}
    misses, times, distances = Counter(), [], []
    accepted = 0
    for row in events:
        if row["event"] != "proposed" or row["command"]["op"] != "follow" or row["seq"] not in sent:
            continue
        seq = row["seq"]
        paths = [folder / f"capture-{i:05d}.jpg" for i in (seq, seq + 1)]
        if not all(path.is_file() for path in paths):
            misses["missing_image"] += 1
            continue
        before, after = [cv.imread(str(path)) for path in paths]
        x, y = row["command"]["points"][0]
        matches = [
            obj["box"]
            for obj in discover(before, 48)
            if abs(sum(obj["box"][::2]) / 2 - x) < 4 and abs(sum(obj["box"][1::2]) / 2 - y) < 4
        ]
        if len(matches) != 1:
            misses["unresolved_box"] += 1
            continue
        box = matches[0]
        tracker = Tracker(before, box, 0, 1, 0)
        start = perf_counter()
        predicted = tracker.update(after, gap, 1, 1)
        times.append(1000 * (perf_counter() - start))
        if not predicted:
            misses[tracker.reason] += 1
            continue
        accepted += 1
        delta = flow(before, after, box)
        if delta is not None:
            distances.append(float(np.linalg.norm(delta - (np.array(predicted[:2]) - box[:2]))))

    def stats(values):
        return np.percentile(values, [50, 95, 100]).round(3).tolist() if values else None

    return dict(
        holds=len(sent),
        gap_ms=gap,
        retained=accepted,
        rejected=misses,
        update_ms_p50_p95_max=stats(times),
        compared=len(distances),
        flow_error_px_p50_p95_max=stats(distances),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    args = parser.parse_args()
    cv.setNumThreads(1)
    print(json.dumps(diagnostic(args.attempt)))
