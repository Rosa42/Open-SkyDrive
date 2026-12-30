"""Diagnose published event timing. No game keys, expected labels, or access to the controller."""

from collections import Counter
from pathlib import Path
import argparse
import json
from statistics import median


def intervals(rows):
    """Measure observable co-occurrence only. A sampled OCR row is not proof of an enabled control."""
    pending = None
    revisions = {}
    segments = []
    active = None
    follow_samples = []
    counts = Counter()
    keys = Counter()
    proposed = None
    tokens = []
    during = []
    for row in rows:
        event = row["event"]
        t = row["t"]
        if event == "bindings":
            tokens = [s["visible"].casefold() for s in row["items"] if s.get("visible") and not s.get("heard")]
        elif event == "speech":
            for msg in row["events"]:
                if msg["kind"] in ("onset", "partial"):
                    if pending is None:
                        pending = t
                elif msg["kind"] in ("gap", "error", "final"):
                    if pending is not None:
                        segments.append((pending, t))
                    pending = None
                    if msg["kind"] == "final" and msg.get("text"):
                        revisions[msg["utterance_id"]] = t
        elif event == "text":
            if any(token in s.casefold() for token in tokens for s in row["observed"] if s):
                counts["caption_samples"] += 1
                if pending is not None:
                    counts["caption_during_asr"] += 1
        elif event == "proposed":
            proposed = row["command"]
        elif event == "denied":
            proposed = None
        elif event == "sent":
            if row["op"] == "press":
                keys[proposed["value"]] += 1
                if pending is not None:
                    during.append(row["seq"])
            if row["op"] == "follow":
                active = (row["seq"], t)
            elif row["op"] == "release" and active is not None:
                follow_samples.append((row["seq"] - active[0], round(t - active[1]), proposed.get("reason")))
                active = None
            proposed = None
    return dict(
        completed_speech_windows=len(segments),
        pending_seconds=round(sum(b - a for a, b in segments) / 1000, 2),
        finalized=len(revisions),
        caption_samples=counts["caption_samples"],
        caption_during_asr=counts["caption_during_asr"],
        presses=dict(keys),
        presses_while_pending=len(during),
        released=len(follow_samples),
        release_next_frame=sum(n == 1 for n, _, _ in follow_samples),
        held_ms_median=median(ms for _, ms, _ in follow_samples) if follow_samples else None,
        released_because=dict(Counter(reason for _, _, reason in follow_samples)),
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", type=Path, nargs="+")
    for folder in parser.parse_args().folders:
        with (folder / "trace.jsonl").open(encoding="utf8") as source:
            metrics = intervals(json.loads(line) for line in source if line.endswith("\n"))
            print(folder.parent.name, folder.name, json.dumps(metrics, ensure_ascii=False))
