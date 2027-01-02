"""Paired estimates for the evaluator, never a live policy or a publication gate.

Accept trusted, audited episode summaries. Missing or unverified rows suppress
the affected comparisons. No task IDs, instructions or actions in the report.
"""

import argparse
from collections import Counter, defaultdict
import csv
from hashlib import sha256
import json
import math
from pathlib import Path
import random
from statistics import fmean

HERE = Path(__file__).resolve().parent
# Bind both the task set and the first-pass exclusions, folds and order.
PLAN_SHA = "8888dc92d376761eef09776c082f80cbf0675ef450707d7ee6b646c42680b6ae"


def load_plan():
    folder = HERE / "results"
    path = folder / "learning_goals/schedule.csv"
    if sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest() != PLAN_SHA:
        raise ValueError("unexpected split or arm order")
    with path.open(encoding="utf-8", newline="") as stream:
        plan = list(csv.DictReader(stream))
    names = sorted(f"{row['domain']}/{row['task_id']}" for row in plan)
    expected = json.loads((folder / "osworld_audit.json").read_bytes())["manifest_sha256"]
    if sha256("\n".join(names).encode()).hexdigest() != expected or len({r["task_id"] for r in plan}) != 360:
        raise ValueError("wrong schedule")
    return plan


def paired(ids, a, b, scores, draws):
    differences = [scores[t, a] - scores[t, b] for t in ids if (t, a) in scores and (t, b) in scores]
    n = len(ids)
    if len(differences) != n or n == 0:
        return dict(planned=n, paired=len(differences), gain_pp=None)
    stats = dict(
        planned=n,
        paired=n,
        gain_pp=100 * fmean(differences),
        improved=sum(d > 0 for d in differences),
        tied=differences.count(0),
        worse=sum(d < 0 for d in differences),
        lost_full=sum(scores[t, b] == 1 and scores[t, a] < 1 for t in ids),
    )
    # Conditional on these runs. Resample task pairs, not actions.
    if draws:
        rng = random.Random(150071)
        means = sorted(100 * fmean(rng.choices(differences, k=n)) for _ in range(draws))
        stats["paired_interval_pp"] = [means[int(0.025 * draws)], means[math.ceil(0.975 * draws) - 1]]
    return stats


def summarize(plan, rows, *, draws=5000):
    arms = defaultdict(list)
    families = defaultdict(list)
    for r in plan:
        family = r["held_out_family"]
        for arm in "CEF" + ("T" if family else ""):
            arms[arm].append(r["task_id"])
        if family:
            families[family].append(r["task_id"])
    expected = {(t, a) for a, ids in arms.items() for t in ids}
    seen = set()
    scores = {}
    issues = Counter()
    for row in rows:
        pair = row["id"], row["arm"]
        if pair not in expected or pair in seen:
            raise ValueError("unplanned or repeated result")
        seen.add(pair)
        if row.get("serious_error") is not False:
            issues["serious_or_unchecked"] += 1
        if row.get("audit_ok") is not True or row.get("cleanup_ok") is not True:
            issues["unverified"] += 1
            continue
        if row["status"] != "scored":
            if row.get("reward") is not None:
                raise ValueError("unscored result has a reward")
            issues["unscored"] += 1
            continue
        value = row["reward"]
        if type(value) not in (float, int) or not 0 <= value <= 1:
            raise ValueError("invalid reward")
        scores[pair] = value
    issues["missing"] = len(expected - seen)
    aggregate = {}
    for arm, ids in arms.items():
        values = [scores[t, arm] for t in ids if (t, arm) in scores]
        complete = len(values) == len(ids)
        aggregate[arm] = dict(
            planned=len(ids),
            scored=len(values),
            mean=fmean(values) if complete else None,
            full_rate=values.count(1) / len(ids) if complete else None,
        )
    groups = {f: paired(ids, "T", "E", scores, draws) for f, ids in families.items()}
    gains = [g["gain_pp"] for g in groups.values() if g["gain_pp"] is not None]
    covered = len(gains) == len(groups) and bool(groups)
    return dict(
        issues=dict(issues),
        complete_and_checked=not any(issues.values()),
        arms=aggregate,
        round_change=paired(arms["C"], "F", "C", scores, draws),
        repeat_net=paired(arms["E"], "F", "E", scores, draws),
        drift=paired(arms["C"], "E", "C", scores, draws),
        transfer_net=paired(arms["T"], "T", "E", scores, draws),
        transfer_families=groups,
        transfer_family_mean_pp=fmean(gains) if covered else None,
        fraction_of_families_improved=sum(d > 0 for d in gains) / len(groups) if covered else None,
    )


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("episodes", type=Path, help="trusted one-episode-per-line JSON")
    args = p.parse_args()
    with args.episodes.open(encoding="utf-8-sig") as f:
        print(json.dumps(summarize(load_plan(), (json.loads(line) for line in f)), indent=2))
