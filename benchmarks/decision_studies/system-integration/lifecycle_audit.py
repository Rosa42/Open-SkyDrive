"""Offline E2 receipts and progress, following sheet_audit on the same inputs.

No task content, coordinates, target values or command strings are exported.
An exit refers to the most recent prior Enter by sequence, not proof that
the edit caused the exit or that the current table is still the same one.
"""

import argparse
from hashlib import sha256
import json
from math import ceil, isfinite
from pathlib import Path
from statistics import median

from sheet_audit import audit


def stats(values):
    ordered = sorted(values)
    if not ordered:
        return None
    if not all(isfinite(v) and v >= 0 for v in values):
        raise ValueError("invalid duration")
    return dict(n=len(values), median=round(median(values), 2), p95=round(ordered[ceil(len(values) * 0.95) - 1], 2))


def clocks(product, log):
    rows = [
        r
        for r in log
        if r["type"] == "timing" and "bound_seq" in r["extra"] and not r.get("command", "").startswith("point ")
    ]
    response = []
    for act, r in zip(product["actions"], rows, strict=True):
        extra = r["extra"]
        elapsed = 1000 * (r["dispatched_t"] - r["frame_t"])
        if not (
            act["seq"] == extra["bound_seq"]
            and act["pressed"]
            and not act["error"]
            and act["verdict"] == "allow"
            and abs(act["elapsed_ms"] - elapsed) < 0.051
        ):
            raise ValueError("action timing mismatch")
        if r.get("app_response_t") is not None:
            if extra.get("app_frame_seq", 0) <= act["seq"]:
                raise ValueError("response is not newer")
            response.append((r["app_response_t"] - r["dispatched_t"]) * 1000)
    return dict(
        dispatched=len(rows),
        observed_changes=len(response),
        risk_ms=stats([r["extra"]["risk_ms"] for r in rows]),
        frame_to_request_ms=stats([1000 * (r["request_t"] - r["frame_t"]) for r in rows]),
        request_to_return_ms=stats([1000 * (r["dispatched_t"] - r["request_t"]) for r in rows]),
        frame_to_return_ms=stats([1000 * (r["dispatched_t"] - r["frame_t"]) for r in rows]),
        return_to_change_ms=stats(response),
    )


def progress(product, result):
    edits = [e for e in product["transactions"] if "enter_seq" in e]
    rounds = []
    offset = 0
    for level in result["rounds"]:
        writes = [ev["ms"] for ev in level["events"] if ev["type"] == "desk-write"]
        voices = [ev["ms"] for ev in level["events"] if ev["type"] == "voice"]
        (end,) = [ev["ms"] for ev in level["events"] if ev["type"] == "desk-score"]
        batch = edits[offset : offset + len(writes)]
        offset += len(writes)
        rounds.append(
            dict(
                level=level["level"],
                writes=len(writes),
                last_write_to_score_ms=end - writes[-1] if writes else None,
                first_write_minus_last_voice_ms=writes[0] - voices[-1] if writes and voices else None,
                revisions=sorted({t["revision"] for t in batch}),
                last_enter_seq=batch[-1]["enter_seq"] if batch else None,
            )
        )
    if offset != len(edits):
        raise ValueError("unmatched write count")
    exits = []
    for row in product.get("field_exits", []):
        if row["reason"] not in (
            "missing_fields",
            "signature_change",
            "frame_reset",
            "speech_gap",
            "pause_failed",
            "recovery_failed",
            "revision_unresolved",
        ) or row["grid"] not in (None, "observed", "unclassified", "no_grid", "competing_grids", "other"):
            raise ValueError("unexpected cause")
        cleaned = {
            k: row[k]
            for k in (
                "seq",
                "revision",
                "grid_age_ms",
                "since_enter_ms",
                "requests",
                "targets",
                "sums",
                "comparison",
                "parsing",
                "deferred",
                "sent",
                "verified_sent",
                "unsettled",
                "committed",
            )
            if k in row
        }
        if any(v is not None and type(v) not in (int, bool) for v in cleaned.values()):
            raise ValueError("non-numeric observation")
        previous = next((e for e in reversed(edits) if e["enter_seq"] < row["seq"]), None)
        exits.append(
            dict(
                **cleaned,
                reason=row["reason"],
                grid=row["grid"],
                previous_enter_seq=previous["enter_seq"] if previous else None,
                previous_read_seq=previous.get("read_seq") if previous else None,
                read_before_exit=bool(previous and previous.get("read_seq", row["seq"]) < row["seq"]),
            )
        )
    return dict(
        rounds=rounds,
        exits=exits if "field_exits" in product else None,
        omitted=product["counts"].get("exit_not_recorded", 0),
    )


def detail(folder):
    report = (folder / "report.json").read_bytes()
    product = json.loads(report)["product"]
    result = json.loads((folder / "result.json").read_bytes())
    (path,) = (folder / "runtime").glob("*/runs/*.jsonl")
    raw = path.read_bytes()
    log = [json.loads(line) for line in raw.splitlines()]
    (end,) = [e for e in log if e["type"] == "run_done"]
    if product["status"] != end["status"]:
        raise ValueError("terminal status mismatch")
    return dict(
        report_sha256=sha256(report).hexdigest(),
        log_sha256=sha256(raw).hexdigest(),
        turns=end["turns"],
        captures=product["captures"]["grabs"],
        kept=product["captures"]["kept"],
        processed=product["counts"]["frames"],
        verified_sent=product["counts"].get("verified_sent", 0),
        repeated_crop_reads=sum(t.get("proof") == "crop_twice" for t in product["transactions"]),
        release_unknown_events=sum(r["type"] == "release_unknown" for r in log),
        timing=clocks(product, log),
        progress=progress(product, result),
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("folders", type=Path, nargs="+")
    args = parser.parse_args()
    out = audit(args.reference, args.folders)
    for attempt, folder in zip(out["attempts"], args.folders, strict=True):
        if attempt["matched"]:
            attempt["detail"] = detail(folder)
    print(json.dumps(out, indent=2, allow_nan=False))


if __name__ == "__main__":
    main()
