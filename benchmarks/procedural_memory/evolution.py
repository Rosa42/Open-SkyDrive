"""T015-C2, model-free, single-threaded simulation in disposable SQLite catalogs.

From the worktree root with PYTHONPATH=scripts;src run
python -X utf8 benchmarks/procedural_memory/evolution.py --output <new-file.json>
Use a new file for each run. All columns except timings are deterministic.
The environment models verification outcomes, not desktop actions or users.

The two interchangeable procedures use opposite edit orders for the same two
fields. Every simulated hour contains *two* independent requests. Score each
policy on the first (hidden) request. An external logger picks one order on
the second request and provides the ONLY observation. This shared-prefix
experiment estimates selection quality under one logging distribution. It
does not simulate the feedback each policy would collect by running alone.

Columns in the output are aligned, one character per hour. A or B represent
a procedure, 1 or 0 a successful or failed result, ? an unverified result,
+ or - an explicit vote, . no vote. test_A and test_B are potential outcomes
for the held-out request. The same uniform draw underlies both, so the more
reliable edit order can only help on that draw. Neither test outcome is ever
given to Catalog. The reverse static comparator always takes the last item
in Catalog's static order, including on ties.
"""

from __future__ import annotations

import argparse
from itertools import islice, permutations
import json
from math import ceil
from pathlib import Path
from random import Random
from tempfile import TemporaryDirectory
from time import perf_counter_ns
from uuid import uuid4

from procedural_memory.catalog import Catalog
from procedural_memory.contract import Draft, Pattern, Profile, STATES


DAY = 86_400_000
HOUR = DAY // 24
PHASE = 12 * 24
HOLDOUT = ((13001, "AB", "honest"), (13002, "BA", "honest"), (13003, "AB", "skew"), (13004, "BA", "skew"))
POLICIES = ("static", "static_reverse", "frequency", "dynamic")
ARMS = {"A": (0, 1), "B": (1, 0)}


def _profile(version="v1"):
    return Profile(
        "fixture.exe/form",
        version,
        "publish",
        ("First", "Second"),
        ("Save",),
        {state: state for state in STATES[:-1]},
    ).key


def _publish(c, order, *, now=0, replace=None):
    if order == "guard":
        pattern = Pattern("guard", (), 0, "none", "invalid")
    else:
        pattern = Pattern("program", ARMS[order], 0, "valid", "any")
    return c.publish(
        Draft(_profile(), pattern, (uuid4().hex,)), approved=True, validation=uuid4().hex, now=now, replace=replace
    )


def _summary(c, mid, now):
    data = c.stats(mid, now=now)
    for key in ("memory_id", "source_refs"):
        del data[key]
    return data


def _wins(columns, start=0, stop=None):
    return {
        policy: sum(columns["test_" + arm][i] == "1" for i, arm in enumerate(columns[policy][start:stop], start))
        for policy in POLICIES
    }


def replay(directory, *, seed, order, votes, days=60, stationary=False):
    """Synthetic *inputs*. Ranking, persisted usage, votes and statistics all use Catalog."""
    if order not in ("AB", "BA") or votes not in ("honest", "skew"):
        raise ValueError("unknown condition")
    path = directory / (uuid4().hex + ".sqlite")
    c = Catalog(path)
    profile = _profile()
    mids = {arm: _publish(c, arm) for arm in order}
    label = {v: k for k, v in mids.items()}
    n = days * 24
    rows = {k: [] for k in ("preferred", "test_A", "test_B", "used", "observed", "vote", *POLICIES)}
    # The held-out draws, logging choices, outcomes, missingness and votes
    # come from separate random streams, fixed before policy evaluation.
    test, assignment, train, missing, rated = [Random(seed * 10 + j) for j in range(5)]
    for i in range(n):
        now = i * HOUR
        # All policies query the same committed prefix, including hour zero.
        static = c.rank(profile, now=now, policy="static")
        rows["static"].append(label[static[0].mid])
        rows["static_reverse"].append(label[static[-1].mid])
        for policy in ("frequency", "dynamic"):
            rows[policy].append(label[c.rank(profile, now=now, policy=policy)[0].mid])

        best = "A" if stationary or i // PHASE % 2 == 0 else "B"
        rows["preferred"].append(best)
        chance = {arm: 0.90 if arm == best else 0.35 for arm in ARMS}
        draw = test.random()
        for arm in ARMS:
            rows["test_" + arm].append("1" if draw < chance[arm] else "0")

        arm = "A" if assignment.random() < 0.70 else "B"
        success = train.random() < chance[arm]
        outcome = "unknown" if missing.random() < 0.12 else ("success" if success else "failure")
        rows["used"].append(arm)
        rows["observed"].append({"unknown": "?", "success": "1", "failure": "0"}[outcome])
        run = uuid4().hex
        if not c.record(mids[arm], run, outcome, now=now + 1):
            raise RuntimeError("duplicate simulation use")
        vote = "."
        if rated.random() < 0.82:
            positive = success if votes == "honest" else arm == "A"
            if not c.feedback(mids[arm], run, positive, now=now + 2):
                raise RuntimeError("missing simulation vote")
            vote = "+" if positive else "-"
        rows["vote"].append(vote)

    columns = {k: "".join(v) for k, v in rows.items()}
    c = Catalog(path, create=False)
    stats = {arm: _summary(c, mid, n * HOUR) for arm, mid in mids.items()}
    explicit = sum(s["positive_feedback_count"] + s["negative_feedback_count"] for s in stats.values())
    return {
        "seed": seed,
        "order": order,
        "votes": votes,
        "events": n,
        "explicit_votes": explicit,
        "successes": _wins(columns),
        "per_phase": [_wins(columns, start, start + PHASE) for start in range(0, n, PHASE)],
        "after_change_24h": [_wins(columns, start, start + 24) for start in range(PHASE, n, PHASE)],
        "oracle_expected_successes": 0.90 * n,
        "stats": stats,
        "columns": columns,
    }


def _denied(action):
    try:
        action()
    except ValueError:
        return True
    return False


def lifecycle(directory):
    """A low-frequency negative rule must stay applicable regardless of voting and program popularity."""
    c = Catalog(directory / "lifecycle.sqlite")
    profile = _profile()
    a, b, guard = [_publish(c, order) for order in ("A", "B", "guard")]
    rotates = [c.cold_preview(profile, now=0, turn=i).mid for i in range(2)] == [a, b]
    c.record(guard, uuid4().hex, "unknown", now=1)
    for i in range(3):
        c.record(a, uuid4().hex, "success", now=i)
    t = 90 * DAY
    c.maintain(now=t)
    report = {
        "rotates_cold": rotates,
        "rare_guard_active": [e.mid for e in c.guards(profile, 0)] == [guard]
        and c.stats(guard, now=t)["use_count"] == 1,
        "old_success_active": [e.mid for e in c.rank(profile, now=t)] == [a],
        "sleeps": c.get(b).status == "sleeping",
        "approval_required": _denied(lambda: c.revalidate(b, approved=False, validation=uuid4().hex, now=t)),
    }
    c.revalidate(b, approved=True, validation=uuid4().hex, now=t)
    report["revalidated"] = {e.mid for e in c.rank(profile, now=t)} == {a, b}
    report["other_version_misses"] = not c.rank(_profile("v2"), now=t) and not c.guards(_profile("v2"), 0)
    new = _publish(c, "A", replace=a, now=t + 1)
    c.record(new, uuid4().hex, "failure", now=t + 2)
    restored = c.rollback(new, approved=True, now=t + 3)
    report["rollback_restored"] = (
        restored == a and c.get(new).status == "superseded" and c.stats(a, now=t + 3)["success_count"] == 3
    )
    new = _publish(c, "A", replace=a, now=t + 4)
    c.withdraw(c.get(a).sources[0], now=t + 5)
    report["withdrawn_blocks_rollback"] = _denied(lambda: c.rollback(new, approved=True, now=t + 6))
    return report


def selection_bias(directory):
    """Adverse control. Lose all failure receipts for A, retain complete evidence for B."""
    c = Catalog(directory / "bias.sqlite")
    mids = {arm: _publish(c, arm) for arm in ARMS}
    counts = {"A": 0, "B": 0}
    for i in range(40):
        for arm, threshold in (("A", 2), ("B", 3)):
            ok = i % 5 < threshold
            counts[arm] += int(ok)
            observed = "success" if ok else ("unknown" if arm == "A" else "failure")
            c.record(mids[arm], uuid4().hex, observed, now=i)
    chosen = c.rank(_profile(), now=40)[0]
    return {
        "preferred": next(arm for arm in ARMS if mids[arm] == chosen.mid),
        "verified_rate_A": c.stats(mids["A"], now=40)["verified_success_rate"],
        "true_rate_A": counts["A"] / 40,
        "true_rate_B": counts["B"] / 40,
    }


def _fixture(path, size, dense):
    """Bulk seed throwaway catalogs only for timing. Ranking and rule queries are unchanged.

    The query's bucket has 20 programs, each with 64 logged runs and votes,
    plus both kinds of guard. Other signatures fill the library. In the dense
    stress case, give *every* program the same signature, with one recent use
    each, to expose any cost before the planner truncates its shortlist.
    """
    c = Catalog(path)
    signature = Profile(
        "fixture.exe/form",
        "v1",
        "publish",
        tuple(f"Field{i}" for i in range(8)),
        ("Save",),
        {s: s for s in STATES[:-1]},
    ).key
    if size < 22 or size > 40_000:
        raise ValueError("unsupported timing size")
    count = size - 2 if dense else 20
    uses = 1 if dense else 64
    programs = [Pattern("program", slots, 0, "valid", "any") for slots in islice(permutations(range(8)), count)]
    guards = [Pattern("guard", (), 0, "valid", "checking"), Pattern("guard", (), 0, "none", "invalid")]
    with c._open(write=True) as db:
        for i in range(size):
            pattern = guards[i] if i < 2 else programs[(i - 2) % count]
            profile = signature if i < 2 + count else f"{(i - 2) // count:032x}"
            mid, proof, source = [uuid4().hex for _ in range(3)]
            db.execute(
                """INSERT INTO memory(mid,family,version,parent,profile,kind,button,body,status,validation,
                          created,updated,checked) VALUES(?,?,1,NULL,?,?,0,?,'active',?,0,64,0)""",
                (mid, mid, profile, pattern.kind, pattern.encode(), proof),
            )
            db.execute("INSERT INTO evidence VALUES(?,?)", (mid, source))
            db.execute("INSERT INTO review VALUES(?,?,0)", (proof, mid))
            if i >= 2:
                for j in range(uses if profile == signature else 1):
                    run = uuid4().hex
                    outcome = "unknown" if j % 13 == 12 else ("failure" if (i + j) % 4 == 0 else "success")
                    db.execute("INSERT INTO usage VALUES(?,?,?,?)", (mid, run, outcome, j))
                    db.execute("INSERT INTO vote VALUES(?,?,?,?)", (mid, run, j, int(outcome == "success")))
        if (
            db.execute("SELECT count(*) FROM memory").fetchone()[0] != size
            or db.execute("PRAGMA foreign_key_check").fetchone()
        ):
            raise RuntimeError("invalid timing fixture")
    return Catalog(path, create=False), signature, count, uses


def _latency(values, budget):
    p95 = sorted(values)[ceil(len(values) * 0.95) - 1] / 1e6
    return {"p95_ms": p95, "budget_ms": budget, "within_budget": p95 <= budget, "ns": values}


def time_scale(directory, *, size, dense=False, repeats=100, warmup=5):
    c, profile, count, uses = _fixture(directory / (uuid4().hex + ".sqlite"), size, dense)
    ranking, checking = [], []
    for i in range(-warmup, repeats):
        start = perf_counter_ns()
        programs = c.rank(profile, now=65)
        between = perf_counter_ns()
        guards = c.guards(profile, 0)
        matching = [g for g in guards if g.pattern.when == "checking"]
        end = perf_counter_ns()
        if len(programs) != count or len(guards) != 2 or len(matching) != 1:
            raise RuntimeError("unexpected retrieval size")
        if i >= 0:
            ranking.append(between - start)
            checking.append(end - between)
    if c.stats(programs[0].mid, now=65)["use_count"] != uses:
        raise RuntimeError("incomplete history")
    return {
        "total": size,
        "applicable_programs": count,
        "uses_per_program": uses,
        "guard_count": len(guards),
        "warmup": warmup,
        "rank": _latency(ranking, 20),
        "guard": _latency(checking, 5),
    }


def experiment(directory):
    drift = []
    for seed, order, votes in HOLDOUT:
        run = replay(directory, seed=seed, order=order, votes=votes)
        print(seed, run["explicit_votes"], run["successes"], flush=True)
        drift.append(run)
    successes = {p: sum(r["successes"][p] for r in drift) for p in POLICIES}
    total = sum(r["events"] for r in drift)
    summary = {
        "events": total,
        "explicit_votes": sum(r["explicit_votes"] for r in drift),
        "successes": successes,
        "rate": {p: n / total for p, n in successes.items()},
        "dynamic_gain_pp": {p: 100 * (successes["dynamic"] - successes[p]) / total for p in POLICIES[:-1]},
    }
    print(summary, flush=True)
    return {
        "kind": "offline synthetic feedback, actual Catalog",
        "parameters": {
            "hours_per_phase": PHASE,
            "preferred_success": 0.9,
            "other_success": 0.35,
            "probability_log_A": 0.7,
            "missing_at_random": 0.12,
            "vote_probability": 0.82,
            "honest": "positive on success",
            "skew": "positive on A regardless of outcome",
        },
        "drift_summary": summary,
        "drift": drift,
        "controls": {
            "stationary": replay(directory, seed=14001, order="AB", votes="honest", days=7, stationary=True),
            "informative_missingness": selection_bias(directory),
        },
        "lifecycle": lifecycle(directory),
        "scale": [time_scale(directory, size=n) for n in (100, 1000, 10000)],
        "dense": [time_scale(directory, size=n, dense=True, repeats=20, warmup=2) for n in (100, 1000, 10000)],
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    with TemporaryDirectory(prefix="pm-evolution-") as scratch:
        report = experiment(Path(scratch))
    for section in ("scale", "dense"):
        for r in report[section]:
            print(section, r["total"], r["rank"]["p95_ms"], r["guard"]["p95_ms"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as f:
        json.dump(report, f, indent=2)
        f.write("\n")


if __name__ == "__main__":
    main()
