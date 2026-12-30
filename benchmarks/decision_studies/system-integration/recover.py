"""Re-read a bounded historical window, with no access to a live controller or actuator."""

from __future__ import annotations

import argparse
import hashlib
import json
import math
from dataclasses import dataclass
from pathlib import Path
import sys
from time import perf_counter

import cv2 as cv

ROOT = Path(__file__).resolve().parents[3]
sys.path[:0] = [str(ROOT / p) for p in ("src", "benchmarks/semantic_perception", "packaging/ppocr")]

from agent import Reader, SemanticStream, discover  # noqa: E402
from association_actions import _table  # noqa: E402
from freefall.perception.records import analyze_records  # noqa: E402
from freefall.perception.visual_records import verify_icons  # noqa: E402
from relation_memory import Memory  # noqa: E402


@dataclass(frozen=True)
class Stamp:
    stream: str
    epoch: int
    seq: int
    ms: float


def consecutive(stamps):
    return (
        len(stamps) == 5
        and bool(stamps[0].stream)
        and all(type(s.seq) is int and s.seq >= 0 and math.isfinite(s.ms) and s.ms >= 0 for s in stamps)
        and all(
            (a.stream, a.epoch) == (b.stream, b.epoch) and b.seq == a.seq + 1 and 0 < b.ms - a.ms <= 250
            for a, b in zip(stamps, stamps[1:])
        )
        and stamps[-1].ms - stamps[0].ms <= 1500
    )


def compatible(first, second):
    return bool(
        first
        and second
        and first.complete
        and second.complete
        and first.markers.intersection(second.markers)
        and second.repeats(first)
    )


@dataclass(frozen=True)
class Historical:
    source: Stamp
    confirmed: Stamp
    pairs: tuple[tuple[str, str], ...]


def recover(stamps, frames, engine, *, alternate=None):
    """Historical association only. The wall clock is never used to refresh capture timestamps."""
    if not consecutive(stamps) or len(frames) != 5:
        return "discontinuous", None
    stream = SemanticStream(stamps[0].stream, max_gap_ms=250, detector=discover)
    seen = []
    for idx, (stamp, picture) in enumerate(zip(stamps, frames, strict=True)):
        if picture is None:
            return "missing", None
        state = stream.feed(picture, stamp.ms, seq=stamp.seq)
        if idx and state["reset"]:
            return "reset", None
        if not idx:
            continue
        if idx % 2:
            sample = stream.sample(picture)
            # Never use an old OCR cache as the second reading.
            reader = alternate if idx == 3 and alternate is not None else engine
            lines = Reader(reader).read(picture)
            continue
        stream.annotate(sample, lines, kind="text")
        view = dict(state, objects=stream.accepted_text(sample))
        result = analyze_records(picture, view)
        if result["kind"] != "records" or not result["stable"] or result["ambiguous"]:
            return "unverified_view", None
        table = _table(view, result)
        if not table or not table.complete or table.stamp != (sample.seq, sample.ms):
            return "incomplete", None
        memory = Memory()
        if not memory.learn(result["records"], stamp.ms, image=picture):
            return "unbound", None
        if len(memory.icons) != len(table.rows):
            return "missing_icons", None
        seen.append((table, memory))
    (first, old), (second, new) = seen
    if not compatible(first, second) or old.original != new.original:
        return "unconfirmed", None
    values = sorted(new.icons)
    left = [old.icons[key] for key in values]
    right = [new.icons[key] for key in values]
    if not all(verify_icons(left, right, i, i) for i in range(len(values))):
        return "ambiguous_icons", None
    return "history_only", Historical(stamps[1], stamps[4], tuple(sorted(new.original.items())))


def _archive(folder):
    # Keep the path private, but never combine indices from different directories.
    return hashlib.sha256(str(folder.resolve()).encode("utf-8")).hexdigest()


def metadata(folder):
    stream = _archive(folder)
    stamps = {}
    with (folder / "trace.jsonl").open(encoding="utf-8") as log:
        for line in log:
            item = json.loads(line)
            if item["event"] != "frame":
                continue
            seq = item["seq"]
            if seq in stamps:
                raise ValueError("duplicate frame")
            stamps[seq] = Stamp(stream, item["epoch"], seq, item["ms"])
    return stamps


def replay(folder, index, start, engine, *, alternate=None):
    stamps = [index[n] for n in range(start, start + 5) if n in index]
    if stamps and stamps[0].stream != _archive(folder):
        raise ValueError("different frame archive")
    frames = []
    begin = perf_counter()
    if consecutive(stamps):
        frames = [cv.imread(str(folder / f"capture-{s.seq:05d}.jpg")) for s in stamps]
    reason, candidate = recover(stamps, frames, engine, alternate=alternate)
    return dict(
        start=start,
        status=reason,
        facts=len(candidate.pairs) if candidate else 0,
        elapsed_ms=round(1000 * (perf_counter() - begin), 2),
    ), candidate


def main():
    from ocr import ScreenOCR

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("starts", nargs="+", type=int)
    parser.add_argument("--cross", action="store_true", help="Detect at 960 pixels on the second read.")
    args = parser.parse_args()
    cv.setNumThreads(1)
    stamps = metadata(args.folder)
    engine = ScreenOCR("cpu", threads=2, limit=800)
    alternate = ScreenOCR("cpu", threads=2, limit=960) if args.cross else None
    for start in args.starts:
        row, _ = replay(args.folder, stamps, start, engine, alternate=alternate)
        print(json.dumps(row))


if __name__ == "__main__":
    main()
