"""Emit JSON Lines from an existing local video, in decoding order."""

import argparse
import json
import math
import sys
from pathlib import Path

import cv2 as cv
from .stream import ChangeStream


def analyze(path, tracker, *, fps=None):
    if not path.is_file():
        raise ValueError("expected an existing local video file")
    if fps is not None and (not math.isfinite(fps) or fps <= 0):
        raise ValueError("expected a positive frame rate")
    cap = cv.VideoCapture(str(path.resolve()))
    try:
        if not cap.isOpened():
            raise ValueError("video decoder could not open file")
        i = 0
        while True:
            ok, frame = cap.read()
            if not ok:
                if i == 0:
                    raise ValueError("no decodable frames")
                break
            ms = 1000 * i / fps if fps else cap.get(cv.CAP_PROP_POS_MSEC)
            if not math.isfinite(ms) or ms < 0 or (i and ms <= tracker.ms):
                raise ValueError("missing or unordered timestamps, use --fps only for known constant-rate video")
            yield tracker.feed(frame, ms, seq=i)
            i += 1
    finally:
        cap.release()


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("video", type=Path)
    p.add_argument("--roi", type=float, nargs=4, metavar=("LEFT", "TOP", "RIGHT", "BOTTOM"), default=(0, 0, 1, 1))
    p.add_argument("--fps", type=float, help="Override timestamps for a known constant-rate source.")
    p.add_argument("--gap-ms", type=float, default=120)
    p.add_argument("--quiet-ms", type=float, default=120)
    p.add_argument("--threshold", type=float, default=12)
    p.add_argument("--no-motion", action="store_true")
    p.add_argument("--all", action="store_true", help="Include every frame, even when there are no new events.")
    args = p.parse_args()
    cv.setNumThreads(1)
    try:
        tracker = ChangeStream(
            "video",
            roi=args.roi,
            motion=not args.no_motion,
            threshold=args.threshold,
            max_gap_ms=args.gap_ms,
            quiet_ms=args.quiet_ms,
        )
        count = events = 0
        for packet in analyze(args.video, tracker, fps=args.fps):
            count += 1
            events += len(packet["events"])
            if args.all or packet["events"] or packet["reset"] or packet["middle_only"]:
                print(json.dumps(packet, allow_nan=False, separators=(",", ":")), flush=True)
        print(f"Decoded {count} frames, emitted {events} events", file=sys.stderr)
    except (ValueError, cv.error) as error:
        p.error(str(error))


if __name__ == "__main__":
    main()
