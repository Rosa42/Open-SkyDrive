"""Join product actions, browser receipts and an exported ten-round result offline."""

from __future__ import annotations

import argparse
import hashlib
import json
from collections import Counter
from pathlib import Path
from types import SimpleNamespace

from arena_host import _ten_round_summary
from run_selection import reconcile


def audit(folder: Path, reference: Path | None = None):
    data = json.loads((folder / "report.json").read_text("utf-8"))
    product = SimpleNamespace(**data["product"])
    events = data["events"]
    matched = reconcile(product, events)
    if matched != data["matched"]:
        raise ValueError("inconsistent receipt summary")
    public = dict(
        attempt=folder.name,
        task=data["task"],
        fps=data["fps"],
        seconds=data["seconds"],
        clicks=data["clicks"],
        instructions_sha256=data["instructions_sha256"],
        planner=data["planner"],
        selector=data["selector"],
        elapsed_s=data["elapsed_s"],
        product=vars(product),
        browser=dict(counts=dict(Counter(event["kind"] for event in events)), matched=matched),
        settlement=data["settlement"],
        result_sha256=data["result_sha256"],
    )
    if data["settlement"] is None:
        if (folder / "result.json").exists():
            raise ValueError("undeclared result")
        return public
    raw = (folder / "result.json").read_bytes()
    if hashlib.sha256(raw).hexdigest() != data["result_sha256"]:
        raise ValueError("result changed")
    result = json.loads(raw.decode("utf-8-sig"))
    if _ten_round_summary(result) != data["settlement"] or not matched:
        raise ValueError("unreconciled result")
    rounds = []
    pressed = 0
    for i, row in enumerate(result["rounds"]):
        downs = [event for event in row["inputs"] if event["type"] == "down"]
        if (
            row["idx"] != i
            or row["earlyClicks"] != 0
            or len(downs) > 1
            or len(row["picks"]) != len(downs)
            or any(e["phase"] != "pick" or e["b"] != 0 for e in downs)
            or bool(downs) == (row["outcome"] == "timeout")
        ):
            raise ValueError("unexpected input or timeout")
        pressed += len(downs)
        rounds.append(
            dict(
                round=i + 1,
                level=row["level"],
                outcome=row["outcome"],
                points=row["points"],
                response_ms=row["rtMs"],
                downs=len(downs),
            )
        )
    if pressed != len(product.actions):
        raise ValueError("game and product disagree on the click count")
    if reference is not None:
        baseline = reference.read_bytes()
        earlier = json.loads(baseline.decode("utf-8-sig"))
        totals = _ten_round_summary(earlier)
        if earlier["game"] != result["game"]:
            raise ValueError("wrong comparison task")
        same = {
            key: sum(a[key] is not None and a[key] == b[key] for a, b in zip(earlier["rounds"], result["rounds"]))
            for key in ("seed", "scriptHash", "params")
        }
        public["comparison"] = dict(
            reference_sha256=hashlib.sha256(baseline).hexdigest(),
            reference_score=totals["average"],
            reference_points=[row["points"] for row in earlier["rounds"]],
            matching_rounds=same,
        )
    return dict(public, rounds=rounds)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--reference", type=Path, help="Optional prior ten-round result JSON for the same task")
    parser.add_argument("attempts", type=Path, nargs="+")
    args = parser.parse_args()
    print(json.dumps([audit(path, args.reference) for path in args.attempts], indent=2, allow_nan=False))
