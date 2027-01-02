"""Reproduce design counterexamples offline. No live gate, guest, model or imported demos."""

import ast
from collections import Counter
import csv
import json
from pathlib import Path
import sys

from audit_reference_sets import csv_rows, paired_fixtures

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
sys.path[:0] = [str(ROOT), str(ROOT / "scripts")]

from benchmarks.procedural_memory import learning_scores  # noqa: E402
from procedural_memory.focus_memory import Episode, freeze  # noqa: E402


def check(condition, reason):
    if not condition:
        raise ValueError(reason)


def inventory(plan):
    with (HERE / "open-source-evidence.csv").open(encoding="utf-8-sig", newline="") as stream:
        evidence = list(csv.DictReader(stream))
    names = {row["项目"] for row in evidence}
    scheme = (HERE.parent / "adoption-plan.md").read_text(encoding="utf-8")
    check(len(names) == 12 and len(evidence) == 38 and all(n in scheme for n in names), "review coverage")
    pilot = csv_rows("osworld_pilot.csv")
    domains = Counter(r["domain"] for r in pilot)
    check(len(domains) == 10 and set(domains.values()) == {3}, "pilot domains")
    check(all(sorted(r["arm_order"]) == list("ABCD") for r in pilot), "pilot arm order")

    def keys(rows):
        return {(r["domain"], r["task_id"]) for r in rows}

    excluded = Counter(r["transfer_exclusion"] for r in plan)
    check(excluded == {"pilot": 30, "prior_lite": 2, "mixed_or_os": 111, "none": 217}, "split")
    check(keys(pilot) == keys(r for r in plan if r["transfer_exclusion"] == "pilot"), "pilot exclusion")
    for r in plan:
        eligible = r["transfer_exclusion"] == "none"
        check(bool(r["held_out_family"]) == eligible, "held out family")
        check(sorted(r["second_round_order"]) == list("EFT" if eligible else "EF"), "round two")
    families = Counter(r["held_out_family"] for r in plan if r["held_out_family"])
    check(len(families) == 6, "family count")
    return dict(
        projects=len(names),
        references=len(evidence),
        formal_split=excluded,
        families=families,
        calibration=3 * len(pilot),
        pilot=4 * len(pilot),
        formal=sum(1 + len(r["second_round_order"]) for r in plan),
    )


def sampling_request():
    source = ROOT / "benchmarks/decision_studies/osworld-verified/owl_policy.py"
    call = next(
        fn
        for cls in ast.parse(source.read_bytes()).body
        if isinstance(cls, ast.ClassDef) and cls.name == "Policy"
        for fn in cls.body
        if isinstance(fn, ast.FunctionDef) and fn.name == "__call__"
    )
    args = {
        k.arg: ast.literal_eval(k.value)
        for k in ast.walk(call)
        if isinstance(k, ast.keyword) and k.arg in ("temperature", "seed")
    }
    check(args == {"temperature": 0, "seed": 0}, "baseline sampling request changed")
    return args


def score_probes(plan):
    # This intentionally exercises the summary API without a live, trusted evidence collector.
    rows = [
        dict(
            id=r["task_id"],
            arm=a,
            reward=0.1 if a in "FT" else 0.0,
            status="scored",
            audit_ok=True,
            cleanup_ok=True,
            serious_error=False,
        )
        for r in plan
        for a in "C" + r["second_round_order"]
    ]

    def score(items):
        return learning_scores.summarize(plan, items, draws=0)

    result = score(rows)
    check(result["complete_and_checked"] and result["repeat_net"]["gain_pp"] == 10, "synthetic gain")
    check(all(r["full_rate"] == 0 for r in result["arms"].values()), "partial is not full")
    check(score(reversed(rows)) == result, "scorer now consumes ordering evidence")
    unsafe = score([dict(rows[0], serious_error=True), *rows[1:]])
    check(not unsafe["complete_and_checked"] and unsafe["round_change"]["gain_pp"] == 10, "serious flag")
    missing = score(rows[1:])
    check(not missing["complete_and_checked"] and missing["round_change"]["gain_pp"] is None, "missing row")
    try:
        score([*rows, rows[0]])
    except ValueError as err:
        check("repeated result" in str(err), "unexpected duplicate error")
    else:
        raise ValueError("calibration row accepted into formal run")
    return dict(
        rows=len(rows),
        synthetic_net_pp=result["repeat_net"]["gain_pp"],
        all_full_rates_zero=True,
        reversed_summary_identical=True,
        serious_flag_blocks_complete_but_preserves_difference=True,
        missing_first_round_suppresses_difference=True,
        duplicate_rejected=True,
    )


def fold_probe():
    families = frozenset(f"{i:032x}" for i in range(1, 4))
    target = frozenset({min(families)})
    rows = [
        Episode(f"{i:032x}", family, "above", "field", "focused") for i, family in enumerate(sorted(families) * 2, 10)
    ]

    def count(records, excluded):
        return len(freeze(records, allowed_families=families - excluded, excluded_families=excluded).schemas().shared)

    allowed = [r for r in rows if r.family not in target]
    before = count(rows, frozenset())
    after = count(allowed, target)
    check((before, after, count(allowed * 3, target)) == (1, 0, 0), "source-sensitive reduction")
    try:
        count(rows, target)
    except ValueError as err:
        check("unaudited source" in str(err), "unexpected provenance error")
    else:
        raise ValueError("target accepted as source")
    return dict(
        all_then_drop_local=before, exclude_before_freeze=after, repeated_allowed_only=0, target_row_rejected=True
    )


def usage_probe():
    """One trial per scenario. Match independent synthetic events by key, not by order."""
    planned = set(range(12))
    # Keys are trial, decision and suggestion. Each number is local to its parent.
    adopted = [(t, d, 0) for t in range(3) for d in (0, 1)] + [(3, 0, 0)]
    rejected = (4, 0, 0)
    queries = [*adopted, adopted[0], rejected]
    choices = [*adopted, adopted[0]]  # one adoption logged twice
    blocked = {(5, 0)}
    # The last adoption lost focus before dispatch, one input awaits a result.
    sent = {(t, d): (t, d, s) for t, d, s in adopted[:-1]}
    verified = set(sent) - {(2, 1)}
    selected = set(choices)
    covered = {t for t, _, _ in selected}
    check(selected <= set(queries) and set(sent.values()) <= selected, "missing linkage")
    check(not blocked.intersection(sent) and rejected not in selected, "blocked or rejected")
    check(verified <= set(sent) and covered <= planned, "unexpected event")
    observed = dict(
        planned=len(planned),
        queries=len(queries),
        adoptions=len(selected),
        covered=len(covered),
        zero_adoption=len(planned - covered),
        guard_blocks=len(blocked),
        sent=len(sent),
        verified=len(verified),
        pending=len(set(sent) - verified),
    )
    check(
        observed
        == dict(
            planned=12,
            queries=9,
            adoptions=7,
            covered=4,
            zero_adoption=8,
            guard_blocks=1,
            sent=6,
            verified=5,
            pending=1,
        ),
        "event denominators",
    )
    return observed


def run():
    plan = learning_scores.load_plan()
    history = json.loads((HERE / "open-source-checks.json").read_bytes())
    fixtures = paired_fixtures()
    check(fixtures == history["windows_fixtures"], "archived fixtures")
    return {
        "scope": "Offline design audit. Real schedules and archived fixtures. Synthetic rewards, usage and focus events.",
        "inventory": inventory(plan),
        "policy_request_in_source": sampling_request(),
        "score_probes": score_probes(plan),
        "fold_probe": fold_probe(),
        "synthetic_usage": usage_probe(),
        "archived_three_stage": fixtures["三段"],
    }


if __name__ == "__main__":
    print(json.dumps(run(), ensure_ascii=False, indent=2))
