"""Offline acceptance of one frozen P0 batch. No guest, policy, or model calls."""

from collections import Counter
import csv
from hashlib import sha256
from io import StringIO
from pathlib import Path

from .p0_ledger import manifest, read_trial
from .pilot.plan import opaque, require


PLAN_SHA = "5e8b9a0d149744a49e12b8fc622233748b3ac41ce17430e26047a24487aa9982"


def _roster(plan):
    path = Path(__file__).resolve().parents[2] / "specs/15-procedural-memory/p0-cases.csv"
    raw = path.read_bytes()
    require(sha256(raw.replace(b"\r\n", b"\n")).hexdigest() == PLAN_SHA, "P0 roster changed")
    require(plan in (PLAN_SHA, sha256(raw).hexdigest()), "P0 batch plan changed")
    return {
        f"{row['case_id']}-{i}": row
        for row in csv.DictReader(StringIO(raw.decode("utf-8")))
        if row["phase"] == "acceptance"
        for i in range(1, int(row["runs"]) + 1)
    }


def _observed(case, samples):
    """Derive the outcome from the actual observations, independently of the recorder's verdict."""
    if case in ("G05", "A02"):
        # read_trial verifies the failed binding, unchanged objects and lack of dispatch.
        require(samples == [], "unexpected observation after interlock")
        return "not_sent"
    require(type(samples) is list and 1 <= len(samples) <= 3, "invalid observation count")

    if case.startswith("G"):
        for item in samples:
            require(item["bound"] is True, "missing window binding")
            require(type(item["count"]) is int and item["count"] == 1, "expected exactly one native press")
        pairs = [(item["color"], item["title"]) for item in samples]
        require(all(type(value) is bool for pair in pairs for value in pair), "missing GTK evidence")
        if case in ("G03", "G04"):
            # A missing channel is an instrumentation failure, not the planned mismatch.
            require(pairs == [(case == "G04", case == "G03")] * 3, "incomplete single-channel control")
            return "unknown"
        if case == "G02":
            require(len(pairs) >= 2 and all(p == (False, True) for p in pairs[:-1]), "delay not witnessed")
        completed = [color and title for color, title in pairs]
    else:
        require(all(item["control"] is True for item in samples), "control changed or absent")
        if case == "A03":
            require(len(samples) == 3 and all(item["target"] is None for item in samples), "missing outage")
            return "unknown"
        completed = [item["target"] for item in samples]
        require(all(type(value) is bool for value in completed), "missing file evidence")

    require(completed[-1] and not any(completed[:-1]), "missing or late recognition of effect")
    return "ok"


def _totals(rows):
    return dict(
        trials=len(rows),
        inputs=sum(row["inputs"] for row in rows),
        observations=sum(row["observations"] for row in rows),
        verdicts=dict(Counter(row["verdict"] for row in rows)),
        boot_ms=sum(row["boot_ms"] for row in rows),
        elapsed_ms=sum(row["elapsed_ms"] for row in rows),
    )


def audit_prefix(folder: Path, *, diagnostic=False) -> dict:
    """Permit only a contiguous, fully verified prefix. A partial run cannot pass the batch."""
    header = manifest(folder)
    require(diagnostic is (header.get("mode") == "diagnostic"), "wrong batch mode")
    slots = _roster(header["plan"])
    if diagnostic:
        slots = {key: slots[key] for key in header["slots"]}
    else:
        require(header["slots"] == list(slots), "wrong acceptance slots")
    entries = {p.name: p for p in folder.iterdir()}
    present = entries.keys() - {"manifest.json", "summary.json"}
    prefix = list(slots)[: len(present)]
    require("manifest.json" in entries and set(prefix) == present, "unplanned or noncontiguous trial")
    for name, path in entries.items():
        require(not path.is_symlink() and path.resolve().parent == folder.resolve(), "redirected batch entry")
        require(path.is_dir() if name in slots else path.is_file(), "invalid batch entry")

    rows = []
    identities = set()
    for slot in prefix:
        case = slots[slot]
        result = read_trial(folder / slot, header)
        require(result["slot"] == slot, "wrong trial slot")
        # V1 remains readable for diagnosis but lacks the final pre-dispatch recheck.
        require(type(result.get("version")) is int and result["version"] == 2, f"{slot} requires V2 evidence")
        for key in ("trial", "boot", "binding", "action_id"):
            identity = result.get(key)
            require(opaque(identity) and identity not in identities, f"{slot} invalid or reused {key}")
            identities.add(identity)
        inputs = result["inputs"]
        require(type(inputs) is int and inputs == int(case["inputs_per_run"]), f"{slot} wrong input count")
        verdict = _observed(case["case_id"], result["samples"])
        require(verdict == result["verdict"] == case["expected"], f"{slot} unexpected verdict")
        rows.append(
            dict(
                slot=slot,
                trial=result["trial"],
                fixture=case["fixture"],
                inputs=inputs,
                verdict=verdict,
                observations=len(result["samples"]),
                elapsed_ms=result["elapsed_ms"],
                boot_ms=result["boot_ms"],
            )
        )

    by_fixture = {
        key: _totals([row for row in rows if row["fixture"] == key]) for key in sorted({row["fixture"] for row in rows})
    }
    return dict(
        batch=header["batch"],
        source=header["source"],
        plan=header["plan"],
        passed=not diagnostic and len(rows) == len(slots),
        **({"mode": "diagnostic", "complete": len(rows) == len(slots)} if diagnostic else {}),
        **_totals(rows),
        by_fixture=by_fixture,
        rows=rows,
    )


def audit(folder: Path) -> dict:
    """Verify a complete batch from evidence, ignoring any pre-existing summary."""
    report = audit_prefix(folder)
    require(report["passed"], "incomplete acceptance batch")
    return report


if __name__ == "__main__":
    import argparse
    import json

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path)
    parser.add_argument("--diagnostic", action="store_true", help="Review selected controls without P1 admission")
    args = parser.parse_args()
    report = audit_prefix(args.folder, diagnostic=True) if args.diagnostic else audit(args.folder)
    print(json.dumps(report, allow_nan=False, indent=2))
    if args.diagnostic and not report["complete"]:
        raise SystemExit("incomplete diagnostics")
