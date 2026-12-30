"""Read only, aggregate counts and timings. No policy, audio, images or model imports."""

from collections import Counter
import json
from math import ceil, isfinite
from pathlib import Path
import sys

LANES = ("edit", "field", "slot")


def check(ok):
    if not ok:
        raise ValueError("Inconsistent decision telemetry")


def inspect_events(events, enabled):
    stats = None
    decisions = {}
    sent = Counter()
    denied = {lane: Counter() for lane in LANES}
    for row in events:
        event = row["event"]
        key = row.get("decision_id")
        if event == "decision_preparation":
            check(enabled and stats is None and type(row["counts"]) is dict)
            stats = Counter(row["counts"])
            for name, value in stats.items():
                check(type(value) is int or (name == "compute_ms" and type(value) is float))
                check(isfinite(value) and value >= 0)
            check(stats["scheduled"] == sum(stats["scheduled_" + lane] for lane in LANES))
            matched = sum(stats["matched_" + lane] for lane in LANES)
            check(matched == stats["matched_ready"] + stats["matched_busy"] <= stats["scheduled"])
            for lane in LANES:
                check(stats["matched_" + lane] <= stats["scheduled_" + lane])
        elif event.removesuffix("_choice") in LANES and event.endswith("_choice") and key is not None:
            check(type(key) is int and key > 0 and key not in decisions)
            ms = row["sonic_ms"]
            check(type(ms) in (int, float) and isfinite(ms) and ms >= 0)
            check(type(row["review"]) is bool)
            decisions[key] = (event.removesuffix("_choice"), ms, row["review"])
        elif key in decisions:
            if event == "sent":
                sent[key] += 1
            elif event == "denied":
                denied[decisions[key][0]][row["reason"]] += 1

    check(enabled == (stats is not None))
    channels = {}
    for lane in LANES:
        keys = [key for key in decisions if decisions[key][0] == lane]
        if not keys:
            continue
        times = sorted(decisions[key][1] for key in keys)
        channels[lane] = dict(
            calls=len(keys),
            fast=sum(t <= 150 for t in times),
            latency_ms=[times[ceil(p * len(keys)) - 1] for p in (0.50, 0.95)],
            used=sum(key in sent for key in keys),
            sent=sum(sent[key] for key in keys),
            denied=dict(denied[lane]),
            reviews=sum(decisions[key][2] for key in keys),
        )
    return dict(preparation=dict(stats) if enabled else None, channels=channels)


def report(root):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "semantic_perception"))
    import audit

    root = root.resolve(strict=True)
    record = audit.audit(root)
    check(not record["issues"])
    raw = audit.read(root, "manifest.json")
    check(record["manifest_sha256"] == audit.digest(raw))
    manifest = audit.parse(raw)
    enabled = manifest.get("prepare_decisions", False)
    check(type(enabled) is bool)
    rows = {}
    for task in manifest["tasks"]:
        if record["tasks"][task]["status"] != "verified":
            rows[task] = dict(status=record["tasks"][task]["status"])
            continue
        data = audit.read(root / task, "trace.jsonl")
        events = (audit.parse(line) for line in data.splitlines())
        rows[task] = dict(
            trace_sha256=audit.digest(data), score=record["tasks"][task]["score"], **inspect_events(events, enabled)
        )
    return dict(run_id=record["run_id"], manifest_sha256=record["manifest_sha256"],
                complete=record["complete"], total=record.get("total"), tasks=rows)


if __name__ == "__main__":
    if len(sys.argv) != 2:
        raise SystemExit("live.py RUN")
    print(json.dumps(report(Path(sys.argv[1])), allow_nan=False, indent=2))
