"""Evaluate a symbolic hypothesis and prepare *evaluator-only* splits, offline.

This is a retrospective check on owned fixtures. No new actions or rewards.
Only the first-stage split is automated: family, provenance, and near-duplicate
audits are still mandatory before admitting any cross-application source.
"""

import argparse
from collections import Counter
import csv
from hashlib import sha256
import json
from pathlib import Path

HERE = Path(__file__).resolve().parent
SOURCES = ("lookup", "route", "label")
FAMILIES = {
    "chrome": "browser",
    "gimp": "gimp",
    "libreoffice_calc": "libreoffice",
    "libreoffice_impress": "libreoffice",
    "libreoffice_writer": "libreoffice",
    "thunderbird": "thunderbird",
    "vlc": "vlc",
    "vs_code": "vscode",
}
ORDERS = ("EFT", "ETF", "FET", "FTE", "TEF", "TFE")


def check(ok, message):
    if not ok:
        raise ValueError(message)


def load(name):
    return json.loads((HERE / "results" / name).read_bytes())


def candidate(item):
    """Find a failed invocation and corrected invocation of the same local slot.
    Only archived contrasts, never a final benchmark score, can corroborate it.
    """
    edges = set()
    for session in item["sessions"]:
        if session["mode"] != "correction":
            continue
        events = session["events"]
        for i in range(len(events) - 5):
            a, b, c, d, e, f = events[i : i + 6]
            if (
                a[0] == e[0] == "invoke"
                and a[1] == e[1]
                and a[1] >= 0
                and b == ["state", -1, "invalid"]
                and c == ["state", -1, a[2]]
                and d == ["state", -1, e[2]]
                and f == ["state", -1, "ready"]
                and a[2] != e[2]
                and {a[2], e[2]} <= {"idle", "checking", "valid"}
            ):
                edges.add((a[2], e[2]))
    if len(edges) != 1:
        return None
    before, after = next(iter(edges))
    if not corroborated(item, (before, after)):
        return None
    return before, after


def corroborated(item, rule):
    before, after = rule
    required = {
        (before, "invoke", "invalid", 0),
        (before, "wait", after, 0),
        (after, "wait", after, 0),
        (after, "invoke", "ready", 1),
    }
    controls = item["controls"].get("guard", [])
    return len(controls) == len(required) and {tuple(c) for c in controls} == required


def induction(sources):
    # One vote per goal. Even unanimous support here only makes a candidate.
    rules = {candidate(item) for item in sources.values()}
    if len(sources) < 2 or len(rules) != 1 or None in rules:
        return None
    return next(iter(rules))


def prior_guard_comparison(rows):
    """Compare the historical *local* guard with no guard; never score our new hypothesis here."""
    arms = {"10": {}, "11": {}}
    for row in rows:
        if row["arm"] not in arms:
            continue
        group = arms[row["arm"]]
        for stage in row["stages"]:
            if stage["job"] != "filter":
                continue
            key = stage["key"]
            check(key not in group and stage["arm"] == row["arm"], "duplicate or wrong arm")
            group[key] = stage
    base, guarded = arms.values()
    check(base and base.keys() == guarded.keys(), "unmatched filter stages")
    for key, left in base.items():
        right = guarded[key]
        for field in ("layout", "delay", "button", "write_order", "input_reference"):
            check(left.get(field) == right.get(field), "fixture conditions changed")
        check(not left["program"] and not right["program"], "unexpected full program")
    return dict(
        stages=len(base),
        without_local_guard=sum(x["success"] for x in base.values()),
        with_local_guard=sum(x["success"] for x in guarded.values()),
        prevented_early=sum(
            base[k]["early"] == 1 and guarded[k]["guard_hit"] and not guarded[k]["early"] for k in base
        ),
    )


def fixture_probe():
    paired = load("paired.json")
    train = paired["training"]
    rule = induction({k: train[k] for k in SOURCES})
    check(rule is not None, "no shared pattern")
    before, after = rule
    return dict(
        scope="Post-hoc, single Win32 fixture. No OSWorld task, new reward or deployed rule.",
        sources=list(SOURCES),
        candidate=dict(
            when=before,
            suppress="invoke",
            request="observe",
            until=after,
            on_match="recheck target and authorization",
            on_unknown="abstain",
        ),
        held_out_goal="filter",
        held_out_controls_consistent=corroborated(train["filter"], rule),
        draft_idle_triggers=any(t[0] == before for t in train["draft"]["controls"]["program"]),
        cold_has_evidence=bool(train["cold"]["controls"]),
        historical_local_guard_only={
            "two_stage": prior_guard_comparison(paired["composite"]),
            "three_stage": prior_guard_comparison(load("transfer.json")["runs"]),
        },
    )


def schedule(manifest, pilot, archive):
    names = sorted(f"{d}/{i}" for d, ids in manifest.items() for i in ids)
    check(len(names) == len({n.split("/")[1] for n in names}) == 360, "wrong denominator")
    check(sha256("\n".join(names).encode()).hexdigest() == archive["manifest_sha256"], "task manifest drift")
    check(set(manifest) == set(FAMILIES) | {"multi_apps", "os"}, "unknown domains")
    with pilot.open(encoding="utf-8-sig", newline="") as stream:
        pilot_rows = list(csv.DictReader(stream))
    pilot_ids = {r["domain"] + "/" + r["task_id"] for r in pilot_rows}
    prior = {n for n in names if n.startswith(("vlc/215dfd39", "vs_code/276cc624"))}
    check(len(prior) == 2 and not prior & pilot_ids, "unknown previous Lite match")
    check(len(pilot_rows) == len(pilot_ids) == 30 and pilot_ids.issubset(names), "bad pilot")
    # Fixed before results. Balance R2 execution order within each stratum.
    groups = Counter()
    records = []
    for name in sorted(names, key=lambda n: sha256(("T015-rounds/" + n).encode()).digest()):
        d, tid = name.split("/")
        reason = (
            "pilot"
            if name in pilot_ids
            else "prior_lite"
            if name in prior
            else "mixed_or_os"
            if d not in FAMILIES
            else "none"
        )
        family = FAMILIES[d] if reason == "none" else ""
        stratum = family or reason
        orders = ORDERS if family else ("EF", "FE")
        order = orders[groups[stratum] % len(orders)]
        groups[stratum] += 1
        records.append(
            dict(domain=d, task_id=tid, transfer_exclusion=reason, held_out_family=family, second_round_order=order)
        )
    return records


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("manifest", type=Path, help="Pinned test_nogdrive.json")
    parser.add_argument("output", type=Path, help="New directory, never a live library")
    args = parser.parse_args()
    rows = schedule(json.loads(args.manifest.read_bytes()), HERE / "osworld_pilot.csv", load("osworld_audit.json"))
    counts = Counter(r["held_out_family"] for r in rows if r["held_out_family"])
    exclusions = Counter(r["transfer_exclusion"] for r in rows if not r["held_out_family"])
    report = dict(
        probe=fixture_probe(),
        schedule_only=dict(
            first_round=len(rows),
            second_round_empty=len(rows),
            second_round_full=len(rows),
            schema_only=sum(counts.values()),
            family_counts=dict(sorted(counts.items())),
            excluded_from_schema_test=dict(sorted(exclusions.items())),
            real_runs=0,
        ),
    )
    args.output.mkdir(parents=True, exist_ok=False)
    with (args.output / "schedule.csv").open("x", encoding="utf8", newline="") as stream:
        writer = csv.DictWriter(stream, fieldnames=list(rows[0]), lineterminator="\n")
        writer.writeheader()
        writer.writerows(rows)
    with (args.output / "summary.json").open("x", encoding="utf8", newline="\n") as stream:
        json.dump(report, stream, ensure_ascii=False, indent=2)
        stream.write("\n")


if __name__ == "__main__":
    main()
