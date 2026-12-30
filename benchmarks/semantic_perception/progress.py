"""Show audited scores and diagnostic counts for one attempt folder. Never enters the policy process."""

from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
from statistics import median

if __package__:
    from .audit import audit
else:
    from audit import audit


def metrics(path):
    """Keep derived diagnostics separate from the official result."""
    counters = Counter()
    latencies = {}
    references = Counter()
    seen = Counter()
    last = {}
    with path.open(encoding="utf8") as rows:
        for line in rows:
            if not line.endswith("\n"):
                break
            row = json.loads(line)
            event = row["event"]
            counters[event] += 1
            if event == "frame":
                last = {k: row.get(k) for k in ("seq", "audio_packets", "active_packets")}
            if event == "time_reference":
                references["unresolved" if row["offset"] is None else "resolved"] += 1
            if event == "speech":
                counters["final_text"] += sum(e["kind"] == "final" and bool(e.get("text")) for e in row["events"])
            if event == "proposed":
                cmd = row["command"]
                kind = "held_pointer" if cmd["op"] in ("move", "release") and not cmd.get("id") else "planner"
                seen[cmd.get("source", kind)] += 1
            if row.get("review"):
                counters["review"] += 1
            if event == "readback":
                counters["readback_" + row["status"]] += 1
            for key in ("planning_ms", "sonic_ms"):
                if key in row:
                    latencies.setdefault(key, []).append(row[key])
    return dict(
        last_sample=last,
        speech_finals=counters["final_text"],
        time_references=dict(references),
        proposed_by_source=dict(seen),
        sent=counters["sent"],
        denied=counters["denied"],
        unconfirmed=counters["readback_unknown"],
        review=counters["review"],
        plan_errors=counters["plan_error"],
        median_ms={k: round(median(v), 2) for k, v in latencies.items()},
    )


def report(folder):
    root = folder.resolve(strict=True)
    status = audit(root)
    for name, task in status["tasks"].items():
        if task["status"] not in ("verified", "legacy_individual", "unsettled"):
            continue
        trace = root / name / "trace.jsonl"
        if not trace.exists() or trace.is_symlink() or trace.resolve().parent != root / name:
            continue
        try:
            task["diagnostics"] = metrics(trace)
        except (ValueError, KeyError, TypeError, OSError):
            task["diagnostics"] = "unavailable"
    return status


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    args = parser.parse_args()
    print(json.dumps(report(args.folder), ensure_ascii=False, indent=2))
