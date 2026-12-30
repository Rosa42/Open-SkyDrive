"""Offline geometry replay and separate scoring. No game access or model imports."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
from pathlib import Path
import re
import sys

# Sample sequence numbers only. These schedule synthetic references, not actions.
# Each row gives segment start, first other view, probe frame and speech anchors.
SCHEDULE = (
    (0, 180, 232, (8, 56, 92, 128, 164)),
    (464, 612, 664, (472, 508, 544, 572, 600)),
    (888, 1036, 1144, (900, 932, 964, 992, 1024)),
    (1344, 1476, 1560, (1352, 1372, 1396, 1412, 1436, 1460)),
)
STEP = 4
END = SCHEDULE[-1][2]
FRAME = re.compile(rb'"event": "frame", "seq": (\d+), "ms": ([0-9.]+),')
SCHEMA = "episode-geometry/1"


def _low_priority():
    if os.name == "nt":
        import ctypes as ct

        kernel = ct.WinDLL("kernel32", use_last_error=True)
        kernel.GetCurrentProcess.restype = ct.c_void_p
        kernel.SetPriorityClass.argtypes = (ct.c_void_p, ct.c_uint32)
        if not kernel.SetPriorityClass(kernel.GetCurrentProcess(), 0x40):  # IDLE_PRIORITY_CLASS
            raise ct.WinError(ct.get_last_error())
    elif hasattr(os, "nice"):
        os.nice(15)
    for name in ("OPENBLAS_NUM_THREADS", "OMP_NUM_THREADS", "MKL_NUM_THREADS"):
        os.environ[name] = "1"


def _samples(folder):
    """Project the evaluator's capture clock onto (seq, ms). Ignore all other events."""
    expected = 0
    last = -1
    with (folder / "trace.jsonl").open("rb") as stream:
        for raw in stream:
            fields = FRAME.search(raw)
            if not fields:
                continue
            seq, ms = int(fields[1]), float(fields[2])
            if seq != expected or not math.isfinite(ms) or ms <= last:
                raise ValueError("Unexpected capture order or missing frame")
            yield seq, ms, (folder / f"capture-{seq:05d}.jpg").read_bytes()
            if seq == END:
                return
            expected += STEP
            last = ms
    raise ValueError("Incomplete capture window")


def _requests(at):
    for start, change, probe, anchors in SCHEDULE:
        if start <= at < change:
            for seq in anchors:
                if seq < at:
                    yield seq, 0
        if at == probe:
            for index, seq in enumerate(anchors):
                for j in range(len(anchors)):
                    yield seq, j - index


def replay(folder):
    _low_priority()
    import cv2 as cv
    import numpy as np

    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
    from freefall.perception.episodes import VisualHistory
    from freefall.perception.regions_fast import discover

    cv.setNumThreads(1)
    cv.ocl.setUseOpenCL(False)
    history = VisualHistory()
    stamp = hashlib.sha256()
    clock = {}
    rows = []
    for seq, ms, data in _samples(folder):
        stamp.update(f"{seq} {ms.hex()} ".encode("ascii") + hashlib.sha256(data).digest())
        image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_COLOR)
        if image is None:
            raise ValueError(f"Undecodable frame {seq}")
        clock[seq] = ms
        # IDs are local indices. No OCR, identity hints or cross-frame tracks.
        objects = [dict(o, id=i, status="observed", text="") for i, o in enumerate(discover(image))]
        state = dict(ms=ms, stream="replay", epoch=1, objects=objects)
        history.update(image, state)
        for anchor, offset in _requests(seq):
            result = history.retrieve(image, state, clock[anchor], offset)
            rows.append([seq, anchor, offset, result["box"] if result else None])
    return dict(schema=SCHEMA, frames=len(clock), source_sha256=stamp.hexdigest(), queries=rows)


def _valid(rect):
    return (
        isinstance(rect, list)
        and len(rect) == 4
        and all(type(c) is int for c in rect)
        and 0 <= rect[0] < rect[2]
        and 0 <= rect[1] < rect[3]
    )


def _classify(rect, truth):
    if rect is None:
        return "abstain"
    x, y, r, b = rect
    u, v, s, t = truth
    overlap = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
    iou = overlap / ((r - x) * (b - y) + (s - u) * (t - v) - overlap)
    if u <= (x + r) / 2 < s and v <= (y + b) / 2 < t:
        return "whole" if iou >= 0.5 else "center_only"
    return "wrong"


def score(predictions, notes):
    """Only this scoring process opens the separate manual reference."""
    section = notes.read_text(encoding="utf8").split("<!-- episode-reference-v1 -->")
    if len(section) != 2:
        raise ValueError("Expected one manual reference")
    labels = json.loads(section[1].strip().removeprefix("~~~json").removesuffix("~~~"))
    if (
        predictions["schema"] != SCHEMA
        or predictions["source_sha256"] != labels["source_sha256"]
        or predictions["frames"] != END // STEP + 1
    ):
        raise ValueError("Wrong replay version or source recording")
    expected = ((seq, anchor, offset) for seq in range(0, END + 1, STEP) for anchor, offset in _requests(seq))
    tests = {}
    results = {}
    for _, _, probe, anchors in SCHEDULE:
        boxes = labels["boxes"][str(probe)]
        if len(boxes) != len(anchors) or not all(_valid(box) for box in boxes):
            raise ValueError("Expected one independent reference box per anchor")
        for i, anchor in enumerate(anchors):
            for j, box in enumerate(boxes):
                tests[(probe, anchor, j - i)] = box
        results[probe] = dict(whole=0, center_only=0, wrong=0, abstain=0, early=0, early_returned=0)
    for key, row in zip(expected, predictions["queries"], strict=True):
        if (
            not isinstance(row, list)
            or len(row) != 4
            or not all(type(v) is int for v in row[:3])
            or tuple(row[:3]) != key
        ):
            raise ValueError("Missing or reordered probe")
        rect = row[3]
        if rect is not None and not _valid(rect):
            raise ValueError("Invalid prediction")
        counts = results[next(probe for probe in results if key[0] <= probe)]
        if key in tests:
            counts[_classify(rect, tests[key])] += 1
        else:
            counts["early"] += 1
            counts["early_returned"] += int(rect is not None)
    totals = {k: sum(group[k] for group in results.values()) for k in next(iter(results.values()))}
    return dict(groups=results, totals=totals)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    modes = parser.add_subparsers(dest="mode", required=True)
    run = modes.add_parser("replay")
    run.add_argument("folder", type=Path)
    run.add_argument("output", type=Path)
    grade = modes.add_parser("score")
    grade.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.mode == "replay":
        data = replay(args.folder)
        with args.output.open("x", encoding="utf8") as handle:
            json.dump(data, handle, allow_nan=False)
        print(f"{data['frames']} frames, {len(data['queries'])} queries, SHA256 {data['source_sha256']}")
    else:
        data = json.loads(args.output.read_text(encoding="utf8"))
        print(json.dumps(score(data, Path(__file__).with_name("NOTES-episodes.md")), indent=2))


if __name__ == "__main__":
    main()
