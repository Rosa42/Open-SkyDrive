"""Paired sensitivity analysis on the frozen T015-C2 outcomes, in memory.

Run from the root with PYTHONPATH=scripts;src
python -X utf8 benchmarks/procedural_memory/feedback_sensitivity.py --output <new-file.json>

This reuses ranking.estimate and the recorded seeds. It adds no real
feedback, database runs or user interactions. 'shared' uses the original
logger's history, never the evaluation result. 'closed' feeds back only the
chosen result after each decision. Both score on the same potential outcomes.
A vote in a closed honest stream describes the chosen result, not the
different original logger request. Vote timing and missing receipt timing
are fixed by the original streams except where a condition changes them.

The original simulation's two requests per hour allow changing the shared
logger's vote or receipt without altering the held-out outcomes. Recovering
missing receipts below is an oracle diagnostic confined to synthetic data.
The original result and source timing observations are never modified.
"""

from __future__ import annotations

import argparse
from hashlib import sha256
import json
from pathlib import Path
from random import Random

from procedural_memory.ranking import RECENT_LIMIT, estimate

SOURCE = Path(__file__).parent / "results" / "evolution.json"
HOUR = 3_600_000
PHASE = 12 * 24
BASELINES = ("static", "static_reverse", "frequency")
CONDITIONS = (
    "original",
    "none",
    "no_unknown_votes",
    "honest",
    "skew_A",
    "skew_B",
    "all_A",
    "all_B",
    "resolve_missing",
    "hide_A_failures",
)
OUTCOMES = {"0": "failure", "1": "success", "?": "unknown"}


def _vote(condition, arm, actual, observed, original):
    if condition.startswith("all_"):
        return condition[-1] == arm
    if original is None or condition == "none" or (condition == "no_unknown_votes" and observed == "?"):
        return None
    if condition == "honest":
        return actual == "1"
    if condition.startswith("skew_"):
        return condition[-1] == arm
    return original


def _scores(history, now):
    return {arm: estimate(uses[-RECENT_LIMIT:][::-1], source_count=1, now=now) for arm, uses in history.items()}


def replay(run, *, policy="dynamic", condition="original", closed=False):
    if policy not in (*BASELINES, "dynamic") or condition not in CONDITIONS:
        raise ValueError("unknown comparison")
    order, cols, n = run["order"], run["columns"], run["events"]
    history = {arm: [] for arm in order}
    training = Random(run["seed"] * 10 + 2)
    choices = []
    votes = unknown_votes = unknown = wins = switch_day_wins = switch_day_events = 0
    adjustment = 0.0
    for i in range(n):
        now = i * HOUR
        if policy == "dynamic":
            scores = _scores(history, now)
            chosen = max(order, key=lambda a: scores[a].score)
            adjustment = max(adjustment, *(abs(e.vote_adjustment) for e in scores.values()))
        elif policy == "frequency":
            chosen = max(order, key=lambda a: len(history[a]))
        else:
            chosen = order[-1] if policy == "static_reverse" else order[0]

        # Only now reveal the reward. No counterfactual result enters history.
        choices.append(chosen)
        result = cols["test_" + chosen][i]
        wins += result == "1"
        if i >= PHASE and i % PHASE < 24:
            switch_day_events += 1
            switch_day_wins += result == "1"

        vote = {".": None, "+": True, "-": False}[cols["vote"][i]]
        observed = cols["observed"][i]
        if closed:
            arm, actual = chosen, result
            observed = "?" if observed == "?" else actual
            if vote is not None:
                vote = actual == "1" if run["votes"] == "honest" else arm == "A"
        else:
            arm = cols["used"][i]
            # Replay the independent logger's RNG from evolution.replay.
            actual = "1" if training.random() < (0.90 if cols["preferred"][i] == arm else 0.35) else "0"
            if observed != "?" and actual != observed:
                raise ValueError("logger outcome does not match frozen stream")
        if condition == "resolve_missing":
            observed = actual
        elif condition == "hide_A_failures" and arm == "A" and actual == "0":
            observed = "?"
        vote = _vote(condition, arm, actual, observed, vote)
        history[arm].append((now + 1, OUTCOMES[observed], vote))
        votes += vote is not None
        unknown += observed == "?"
        unknown_votes += observed == "?" and vote is not None

    return {
        "seed": run["seed"],
        "events": n,
        "wins": wins,
        "switch_day_events": switch_day_events,
        "switch_day_wins": switch_day_wins,
        "votes": votes,
        "unknown": unknown,
        "unknown_votes": unknown_votes,
        "selected_A": choices.count("A"),
        "choices": "".join(choices),
        "final": {arm: rating.details() for arm, rating in _scores(history, n * HOUR).items()},
        "max_abs_vote_adjustment": adjustment,
    }


def _validate(run, baseline):
    if (
        baseline["choices"] != run["columns"]["dynamic"]
        or baseline["wins"] != run["successes"]["dynamic"]
        or baseline["votes"] != run["explicit_votes"]
        or any(baseline["final"][arm] != run["stats"][arm]["explanation"] for arm in "AB")
    ):
        raise ValueError("shared replay diverged from frozen SQLite evidence")


def _paired(run, sample, reference):
    # Compare after both runs have ended. No paired data reaches the scorer.
    gained = lost = changed = 0
    for i, (new, old) in enumerate(zip(sample["choices"], reference["choices"], strict=True)):
        if new != old:
            changed += 1
            diff = int(run["columns"]["test_" + new][i]) - int(run["columns"]["test_" + old][i])
            gained += diff > 0
            lost += diff < 0
    item = {k: v for k, v in sample.items() if k not in ("choices", "final", "max_abs_vote_adjustment")}
    return item | {"changed": changed, "gained": gained, "lost": lost}


def _section(runs, closed):
    table = {}
    references = {}
    for name in (*CONDITIONS, *BASELINES):
        seeds = []
        for run in runs:
            if name in BASELINES:
                sample = replay(run, closed=closed, policy=name)
                if not closed and sample["choices"] != run["columns"][name]:
                    raise ValueError("baseline replay diverged from catalog")
            else:
                sample = replay(run, closed=closed, condition=name)
            if name == "original":
                if not closed:
                    _validate(run, sample)
                reference = sample
                references[run["seed"]] = sample
            else:
                reference = references[run["seed"]]
            seeds.append(_paired(run, sample, reference))
        total = {k: sum(s[k] for s in seeds) for k in seeds[0] if k != "seed"}
        table[name] = {"total": total, "seeds": seeds}
    return table


def report(runs):
    if [r["seed"] for r in runs] != [13001, 13002, 13003, 13004] or any(r["events"] != 1440 for r in runs):
        raise ValueError("expected the four original sixty-day streams")
    digest = sha256(json.dumps(runs, sort_keys=True, separators=(",", ":")).encode("utf8")).hexdigest()
    return {
        "kind": "in-memory paired sensitivity analysis of existing synthetic data",
        "frozen_drift_sha256": digest,
        "design": {
            "shared": "original logger histories and held-out rewards",
            "closed": "each policy sees only its own chosen reward after selection, original receipt and vote timing",
            "original": "dynamic rank, original honest or skewed vote generation per seed",
            "none": "remove all votes",
            "no_unknown_votes": "mask votes attached to unknown outcomes",
            "honest": "vote matches simulated success at original vote times",
            "skew_A_or_B": "approve only that arm at original vote times",
            "all_A_or_B": "approve only that arm, cast a vote every hour",
            "resolve_missing": "replace unknown receipts with synthetic ground truth",
            "hide_A_failures": "also mask every A failure as unknown, keep votes",
            "changed_gained_lost": "paired with original dynamic in the same section",
            "switch_day": "first 24 hours after each of four changes per seed",
        },
        "shared": _section(runs, closed=False),
        "closed": _section(runs, closed=True),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if args.output.exists():
        parser.error("choose a new output path")
    results = report(json.loads(SOURCE.read_text(encoding="utf8"))["drift"])
    args.output.parent.mkdir(parents=True, exist_ok=True)
    with args.output.open("x", encoding="utf8", newline="\n") as out:
        json.dump(results, out, indent=2)
        out.write("\n")
    for section in ("shared", "closed"):
        for name, row in results[section].items():
            print(section, name, row["total"])


if __name__ == "__main__":
    main()
