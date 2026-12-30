"""Join out-of-process counters to recorded frame clocks. No live probes or scoring."""

from __future__ import annotations

import argparse
from bisect import bisect_right
from collections import Counter
import json
from math import isfinite
from pathlib import Path
from statistics import median


MAX_AGE = 11_000
LOW_MIB = 2_048
BANDS = ("low", "higher", "unknown")
METRICS = ("available_mib", "frequency_mhz", "worker_rss_mib", "cpu_total_pct", "worker_cores")


def stats(values):
    clean = [v for v in values if v is not None]
    return [len(clean), min(clean), round(median(clean), 4), max(clean)] if clean else [0, None, None, None]


def band(memory):
    return "unknown" if memory is None else "low" if memory < LOW_MIB else "higher"


def distribution(items):
    result = {}
    for name in BANDS:
        ms = sum(exposure[name] for _, exposure in items)
        hits = [r for task, _ in items for r in task["resets"] if band(r[3]) == name]
        typed = sum(r[-1] for r in hits)
        result[name] = dict(
            seconds=round(ms / 1000, 3),
            resets=len(hits),
            after_type=typed,
            per_min=round(len(hits) * 60000 / ms, 4) if ms else None,
            other_per_min=round((len(hits) - typed) * 60000 / ms, 4) if ms else None,
        )
    return result


def window(host, rows):
    frames, resets, typed = {}, {}, set()
    last = None
    for row in rows:
        event = row["event"]
        if event == "frame":
            seq, ms = row["seq"], row["ms"]
            if not isfinite(ms) or (last is not None and (seq <= last or ms <= frames[last])):
                raise ValueError("frame sequence or clock out of order")
            frames[seq] = ms
            last = seq
        elif event == "timing" and row["reset"] not in (None, "initial"):
            if row["seq"] in resets:
                raise ValueError("duplicate reset")
            resets[row["seq"]] = row["reset"]
        elif event == "sent" and row["op"] == "type":
            typed.add(row["seq"])
    if len(frames) < 2 or (resets.keys() | typed) - frames.keys():
        raise ValueError("missing corresponding frames")
    start, end = min(frames.values()), max(frames.values())
    samples = [s for s in host if start <= s["at_ms"] <= end]
    times = [s["at_ms"] for s in samples]
    metrics = {}
    for key in METRICS:
        # CPU counters describe the interval since the last poll. The first
        # within each window has no in-window start, including process startup.
        selected = samples[1:] if key in ("cpu_total_pct", "worker_cores") else samples
        metrics[key] = stats(s[key] for s in selected)
    exposure = Counter(unknown=end - start)
    for s, stop in zip(samples, (times + [end])[1:], strict=True):
        duration = min(MAX_AGE, stop - s["at_ms"])
        exposure[band(s["available_mib"])] += duration
        exposure["unknown"] -= duration
    records = []
    for seq, reason in sorted(resets.items()):
        ms = frames[seq]
        i = bisect_right(times, ms) - 1
        match = i >= 0 and ms - times[i] < MAX_AGE
        available = samples[i]["available_mib"] if match else None
        lag = round(ms - times[i], 2) if match else None
        records.append([seq, round(ms, 3), reason, available, lag, seq - 1 in typed])
    task = dict(
        frame_ms=[round(start, 3), round(end, 3)],
        frames=len(frames),
        sample_ms=[times[0], times[-1]] if times else None,
        metrics=metrics,
        type_sent=len(typed),
        reset_counts=dict(Counter(resets.values())),
        resets=records,
    )
    task["bands"] = distribution([(task, exposure)])
    return task, exposure


def summarize(host, traces):
    times = [s["at_ms"] for s in host]
    if not times or not all(map(isfinite, times)) or any(a >= b for a, b in zip(times, times[1:], strict=False)):
        raise ValueError("missing or unordered host samples")
    data = {name: window(host, rows) for name, rows in traces.items()}
    order = sorted(data, key=lambda k: data[k][0]["frame_ms"][0])
    for prev, cur in zip(order, order[1:], strict=False):
        if data[prev][0]["frame_ms"][1] >= data[cur][0]["frame_ms"][0]:
            raise ValueError("overlapping frame windows")
    peak = max(order, key=lambda k: len(data[k][0]["resets"]))
    mixed = [name for name in order if all(data[name][1][k] > 0 for k in ("low", "higher"))]
    return dict(
        host_samples=len(host),
        host_ms=[times[0], times[-1]],
        low_below_mib=LOW_MIB,
        max_age_ms_exclusive=MAX_AGE,
        in_window_samples=sum(task["metrics"]["available_mib"][0] for task, _ in data.values()),
        reset_counts=dict(Counter(r[2] for task, _ in data.values() for r in task["resets"])),
        metric_columns=["n", "min", "median", "max"],
        reset_columns=["seq", "frame_ms", "reason", "available_mib", "sample_age_ms", "after_type"],
        mixed_tasks=mixed,
        all=distribution(list(data.values())),
        omitted_task=peak,
        without_peak=distribution([data[name] for name in order if name != peak]),
        tasks={name: data[name][0] for name in order},
    )


def read(path):
    with path.open(encoding="utf8") as source:
        for line in source:
            yield json.loads(line)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("load", type=Path)
    parser.add_argument("run", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    rows = {p.parent.name: read(p) for p in sorted(args.run.glob("*/trace.jsonl"))}
    report = summarize(list(read(args.load)), rows)
    args.output.write_text(json.dumps(report, indent=2, allow_nan=False) + "\n", encoding="utf8")
