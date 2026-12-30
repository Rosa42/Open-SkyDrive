"""Extract anonymized timing only from a verified individual settlement."""

import hashlib
import json
from math import floor, ceil, isfinite
from pathlib import Path
import sys


def require(ok):
    if not ok:
        raise ValueError("Unbound clock or incomplete trace")


def windows(events):
    frame, proposed, writes = {}, {}, {}
    lo, hi = -float("inf"), float("inf")
    for event in events:
        t = event["t"]
        require(isfinite(t))
        if event["event"] == "frame":
            seq = event["seq"]
            require(seq not in frame and isfinite(event["ms"]))
            frame[seq] = event
            lo = max(lo, event["ms"] - t)
        elif event["event"] == "proposed":
            key = event["proposal_id"]
            require(key not in proposed)
            proposed[key] = event
        elif event["event"] == "sent" and event["op"] == "type":
            key = event["proposal_id"]
            require(key in proposed and key not in writes)
            before = proposed[key]
            sent = event["dispatch_ms"]
            require(before["seq"] == event["seq"] and before["t"] <= t and isfinite(sent))
            lo, hi = max(lo, sent - t), min(hi, sent - before["t"])
            writes[key] = event
    # Log t is rounded to hundredths. Round the final bounds outwards as well.
    lo -= 0.02
    hi += 0.02
    require(writes and lo <= hi)
    rows = []
    for event in writes.values():
        seq = event["seq"]
        require(seq in frame and seq + 1 in frame)
        active, following = frame[seq], frame[seq + 1]
        captured = active["ms"]
        dt = following["ms"] - captured
        dispatch = event["dispatch_ms"] - captured
        lower = max(dispatch, event["t"] + lo - captured)
        upper = min(dt, event["t"] + hi - captured)
        require(0 <= dispatch <= lower <= upper <= dt and dt > 0)
        rows.append(dict(
            dispatch=round(dispatch, 3),
            receipt_low=floor(lower * 1000) / 1000,
            receipt_high=ceil(upper * 1000) / 1000,
            next=round(dt, 3),
            gap=active["epoch"] != following["epoch"],
        ))
    return rows


def extract(root, task):
    sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "semantic_perception"))
    import audit

    report = audit.audit(root)
    require(not report["issues"] and report["tasks"].get(task, {}).get("status") == "verified")
    data = audit.read(root / task, "trace.jsonl")
    return dict(run_id=report["run_id"], trace_sha256=hashlib.sha256(data).hexdigest(),
                windows=windows(audit.parse(line) for line in data.splitlines()))


if __name__ == "__main__":
    if len(sys.argv) != 3:
        raise SystemExit("windows.py RUN VERIFIED_TASK")
    print(json.dumps(extract(Path(sys.argv[1]).resolve(strict=True), sys.argv[2]), allow_nan=False, indent=2))
