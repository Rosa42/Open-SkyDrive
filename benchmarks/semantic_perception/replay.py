"""Continuous full-frame replay. Source folder names and evaluation data stay outside the policy."""

import argparse
from collections import Counter
import json
from pathlib import Path
import sys
from time import perf_counter
import cv2 as cv
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from freefall.perception.semantic import SemanticStream


def report(images, decider):
    stream = SemanticStream("capture")
    counts = Counter()
    latencies = []
    longest = 0
    run = 0
    choices = []
    for seq, (image, ms) in enumerate(images):
        start = perf_counter()
        state = stream.feed(image, ms, seq=seq)
        latencies.append((perf_counter() - start) * 1000)
        counts.update(o["status"] for o in state["objects"])
        if state["reset"]:
            counts[state["reset"]] += 1
        if state["middle_only"]:
            counts["transient_frames"] += 1
        histories = [seq - o["since"] + 1 for o in state["objects"]]
        longest = max(longest, max(histories, default=0))
        run += int(max(histories, default=0) >= 3)
        if decider and seq > 0 and seq % 90 == 0:
            # A diagnostic choice, not an Arena response. No task identifier or target coordinates.
            summary = Counter(o["status"] for o in state["objects"])
            query = (
                f"Observe the screen. Scene {state['phase']}, {summary['moved']} moving regions, "
                f"{summary['tracked']} stable, {summary['appeared']} appeared, "
                f"{len(state['middle_only'])} transient changes. Choose what to attend to next."
            )
            result = decider.choose(
                query,
                {
                    "track": "Track moving regions in the changing scene",
                    "inspect": "Identify newly appeared or transient regions",
                    "observe": "Observe a stable screen and wait for changes",
                },
            )
            choices.append(
                dict(
                    seq=seq,
                    query=query,
                    choice=result.choice,
                    route=result.route,
                    confidence=result.confidence,
                    review=result.needs_review,
                    ms=result.latency_ms,
                )
            )
    return dict(
        frames=len(latencies),
        events=counts,
        longest_track_frames=longest,
        frames_with_3_frame_track=run,
        over_33ms=sum(v > 1000 / 30 for v in latencies),
        processing_ms=np.round(np.percentile(latencies, [50, 95, 99]), 3).tolist(),
        decisions=choices,
    )


def frames(folder, limit):
    rows = json.loads((folder / "frames.json").read_text(encoding="utf8"))
    for row in rows[:limit]:
        path = (folder / row["file"]).resolve()
        if path.parent != folder.resolve() or path.suffix != ".jpg":
            raise ValueError("expected local JPEG")
        yield cv.imread(str(path)), row["arrival_ms"]


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("source", type=Path)
    parser.add_argument("output", type=Path)
    parser.add_argument("--limit", type=int)
    parser.add_argument("--sonic", action="store_true")
    args = parser.parse_args()
    cv.setNumThreads(1)
    model = None
    if args.sonic:
        from freefall.decide import get_decider

        model = get_decider("sonic:pro")
    results = {}
    for folder in sorted(args.source.iterdir()):
        if (folder / "frames.json").is_file():
            data = report(frames(folder, args.limit), model)
            print(folder.name, data["frames"], data["processing_ms"], len(data["decisions"]), flush=True)
            results[folder.name] = data
            args.output.write_text(json.dumps(results, indent=2), encoding="utf8")
