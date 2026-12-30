"""Read-only comparison of complete, serial runs with a common configuration."""

import argparse
import json
from pathlib import Path
from statistics import mean, pstdev

if __package__:
    from . import audit as ledger
else:
    import audit as ledger


def _ended(root, manifest, report):
    last = manifest["tasks"][-1]
    result = ledger.read(root / last, "result.json")
    receipt = ledger.parse(ledger.read(root / last, "attempt.json"))
    ledger.require(receipt["result_sha256"] == ledger.digest(result), "changed_result")
    points, _, _, end = ledger.public_score(last, ledger.parse(result))
    ledger.require(report["tasks"][last]["score"] == points, "changed_score")
    return end


def _configuration(manifest):
    # Compare every named source and model digest. Zip timestamps can differ.
    if (
        not manifest["archive_sha256"]
        or not manifest["source_hashes"]
        or not manifest["arena"]["ok"]
        or not manifest["provenance"]
        or manifest["speech"] is not True
        or len(manifest["tasks"]) != len(ledger.TASKS)
        or set(manifest["tasks"]) != set(ledger.TASKS)
    ):
        raise ValueError("incomplete configuration")
    return {k: v for k, v in manifest.items() if k not in {"date", "archive_sha256", "run_id"}}


def compare(roots):
    """Include every requested entry, withhold aggregate data on any mismatch."""
    runs, issues, seen, totals = [], [], set(), []
    previous = config = None
    for i, folder in enumerate(roots, 1):
        row = {"index": i}
        runs.append(row)
        try:
            root = Path(folder).resolve(strict=True)
            raw = ledger.read(root, "manifest.json")
            manifest = ledger.parse(raw)
            report = ledger.audit(root)
            uid = report["run_id"]
            row.update(run_id=uid, date=manifest["date"], manifest_sha256=report["manifest_sha256"])
            if report["manifest_sha256"] != ledger.digest(raw) or not uid or uid != manifest["run_id"]:
                issues.append([i, "manifest_mismatch"])
                continue
            if uid in seen:
                issues.append([i, "duplicate_run"])
            seen.add(uid)
            if not report["complete"] or report["issues"]:
                row.update(
                    audit_issues=report["issues"],
                    failed={task: entry for task, entry in report["tasks"].items() if entry["status"] != "verified"},
                )
                issues.append([i, "incomplete_run"])
                continue
            current = _configuration(manifest)
            if manifest.get("action_trace_version") not in (4, 5):
                issues.append([i, "requires_action_trace_v4_or_v5"])
            if config is not None and current != config:
                keys = sorted(
                    k
                    for k in current.keys() | config.keys()
                    if k not in config or k not in current or current[k] != config[k]
                )
                issues.append([i, "configuration_changed", keys])
            if config is None:
                config = current
            start = ledger.stamp(manifest["date"])
            if previous is not None and start <= previous:
                issues.append([i, "overlap_or_out_of_order"])
            previous = _ended(root, manifest, report)
            scores = {k: report["tasks"][k]["score"] for k in manifest["tasks"]}
            total = sum(scores.values())
            if total != report["total"] or previous <= start:
                issues.append([i, "inconsistent_run"])
                continue
            totals.append(total)
            row.update(scores=scores, total=total, mean=total / len(scores))
        except (OSError, ValueError, KeyError, TypeError, IndexError, AttributeError, OverflowError):
            issues.append([i, "invalid_or_missing_evidence"])
    if len(runs) < 3:
        issues.append([0, "need_three_runs"])
    result = dict(comparable=not issues, issues=issues, runs=runs)
    if not issues:
        reached = sum(n >= 500 * len(ledger.TASKS) for n in totals)
        result.update(
            reached=reached,
            all_reached=reached == len(runs),
            worst_total=min(totals),
            mean_total=mean(totals),
            std_total=pstdev(totals),
        )
    return result


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path, help="Run folders in original chronological order")
    report = compare(parser.parse_args().folders)
    print(json.dumps(report, indent=2))
    return 0 if report["comparable"] else 2


if __name__ == "__main__":
    raise SystemExit(main())
