"""Offline checks for the open-source survey. Only aggregate counts leave the evaluator."""

import argparse

import csv
from hashlib import sha256
import io
import json
from pathlib import Path

BENCH = Path(__file__).resolve().parents[3] / "benchmarks" / "procedural_memory"
EXPECTED = {
    "results/learning_goals/schedule.csv": "8888dc92d376761eef09776c082f80cbf0675ef450707d7ee6b646c42680b6ae",
    "osworld_pilot.csv": "e21564795dcde23631606f687eb930de714c32ee6ff12b6f8b50bb4ecc65e32f",
    "results/call_usage_v1/scenarios.csv": "0c6624ee74b23a60f627aa77664120642cc0cf068faa140a1ca3ae7c4fcec1bf",
}
EXTERNAL = "d8b7a93f510337f75918ea83bec678f413131cbfcb74da1a217e9ac099d24942"


def csv_rows(name):
    raw = (BENCH / name).read_bytes().replace(b"\r\n", b"\n")
    if sha256(raw).hexdigest() != EXPECTED[name]:
        raise ValueError(f"Survey input differs from the reviewed snapshot: {name}")
    return list(csv.DictReader(io.StringIO(raw.decode("utf-8-sig"))))


def overlaps(path):
    raw = path.read_bytes()
    if sha256(raw).hexdigest() != EXTERNAL:
        raise ValueError("Use the exact Work2Skill selected_task_ids.json referenced in the report.")
    external = json.loads(raw)
    if not isinstance(external, list) or len(external) != len(set(external)):
        raise ValueError("Expected unique external IDs.")
    external = set(external)
    schedule = csv_rows("results/learning_goals/schedule.csv")
    tasks = {r["task_id"] for r in schedule}
    pilot = {r["task_id"] for r in csv_rows("osworld_pilot.csv")}
    folds = {r["held_out_family"] for r in schedule} - {""}
    transfer = {r["task_id"] for r in schedule if r["held_out_family"]}
    if len(tasks) != len(schedule) or pilot != {r["task_id"] for r in schedule if r["transfer_exclusion"] == "pilot"}:
        raise ValueError("Inconsistent trial IDs.")
    if pilot & transfer:
        raise ValueError("A pilot task appears in transfer.")

    def counts(ids):
        return {"total": len(ids), "same_id": len(ids & external), "unmatched": len(ids - external)}

    return {
        "work2skill_ids": len(external),
        "external_only": len(external - tasks),
        "schedule": counts(tasks),
        "pilot": counts(pilot),
        "transfer_candidates": counts(transfer),
        "transfer_families": {
            name: counts({r["task_id"] for r in schedule if r["held_out_family"] == name}) for name in sorted(folds)
        },
    }


def delta(challenger, baseline):
    return {"wins": len(challenger - baseline), "losses": len(baseline - challenger)}


def paired_fixtures():
    rows = csv_rows("results/call_usage_v1/scenarios.csv")
    result = {}
    for suite in sorted({r["场景集"] for r in rows}):
        cases = [r for r in rows if r["场景集"] == suite]
        arms = ("空库", "仅守卫", "仅程序", "程序与守卫")
        by_arm = {a: {r["场景"]: r for r in cases if r["配置"] == a} for a in arms}
        keys = by_arm["空库"].keys()
        if len(cases) != len(keys) * len(arms) or any(rows.keys() != keys for rows in by_arm.values()):
            raise ValueError("Unpaired or duplicate scenario.")
        solved = {a: {k for k, r in group.items() if r["整题成功"] == "1"} for a, group in by_arm.items()}
        if {r["整题成功"] for r in cases} - {"0", "1"}:
            raise ValueError("Non-binary fixture result.")

        result[suite] = {
            "scenarios": len(keys),
            "solved": {a: len(solved[a]) for a in arms},
            "guard_vs_empty": delta(solved["仅守卫"], solved["空库"]),
            "joint_vs_guard": delta(solved["程序与守卫"], solved["仅守卫"]),
            "joint_program_adoptions": sum(int(r["采纳程序"]) for r in by_arm["程序与守卫"].values()),
        }
    return result


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("selected_task_ids", type=Path)
    args = parser.parse_args()
    report = {
        "scope": "ID intersections and archived Windows fixture outcomes only. No live model or OSWorld scores.",
        "work2skill_revision": "f2ecdc9992749952864d05fb864d670b782dee0a",
        "overlap": overlaps(args.selected_task_ids),
        "windows_fixtures": paired_fixtures(),
    }
    print(json.dumps(report, ensure_ascii=False, indent=2))
