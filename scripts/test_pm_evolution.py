"""T015-C2. Qualify the benchmark with a small, separate development seed."""

from pathlib import Path
import json

from benchmarks.procedural_memory import evolution as ev
from procedural_memory.ranking import estimate


def test_selection_is_scored_on_an_unseen_request_before_the_logged_event(tmp_path):
    run = ev.replay(tmp_path, seed=7, order="BA", votes="skew", days=2)
    cols = run["columns"]
    assert run["events"] == len(cols["used"]) == 48
    assert {len(v) for v in cols.values()} == {48}
    assert cols["dynamic"][0] == "B"  # no use at all at the first decision
    assert cols["static"] == "B" * 48
    assert cols["static_reverse"] == "A" * 48
    assert cols["frequency"] == "".join("A" if cols["used"][:i].count("A") > i / 2 else "B" for i in range(48))
    assert set(cols["observed"]) == {"1", "0", "?"}
    assert set(cols["vote"]) == {"+", "-", "."}
    assert run["explicit_votes"] == 48 - cols["vote"].count(".")
    for name, count in run["successes"].items():
        assert count == sum(cols["test_" + x][i] == "1" for i, x in enumerate(cols[name]))
    for arm, stats in run["stats"].items():
        assert stats["use_count"] == cols["used"].count(arm)
        assert stats["unknown_count"] == sum(x == arm and y == "?" for x, y in zip(cols["used"], cols["observed"]))
        assert abs(stats["explanation"]["vote_adjustment"]) <= 0.05


def test_holdout_clock_and_outcomes_are_independent_of_order_and_ratings(tmp_path):
    first = ev.replay(tmp_path, seed=8, order="AB", votes="skew", days=2)
    second = ev.replay(tmp_path, seed=8, order="BA", votes="honest", days=2)
    for key in ("preferred", "used", "observed", "test_A", "test_B"):
        assert first["columns"][key] == second["columns"][key]
    assert first["columns"]["vote"] != second["columns"]["vote"]
    assert first["columns"]["static"] == second["columns"]["static_reverse"]


def test_retention_revalidation_rollback_and_bias_are_not_simulated_rankers(tmp_path):
    out = ev.lifecycle(tmp_path)
    for key in (
        "rotates_cold",
        "rare_guard_active",
        "old_success_active",
        "sleeps",
        "approval_required",
        "revalidated",
        "other_version_misses",
        "rollback_restored",
        "withdrawn_blocks_rollback",
    ):
        assert out[key] is True
    skew = ev.selection_bias(tmp_path)
    assert skew["preferred"] == "A"
    assert skew["verified_rate_A"] == 1.0
    assert skew["true_rate_A"] < skew["true_rate_B"]


def test_timing_reopens_catalog_and_queries_a_populated_bucket(tmp_path):
    sample = ev.time_scale(tmp_path, size=100, repeats=3, warmup=1)
    assert sample["total"] == 100
    assert sample["applicable_programs"] == 20
    assert sample["guard_count"] == 2
    assert sample["uses_per_program"] == 64
    for stage in ("rank", "guard"):
        assert len(sample[stage]["ns"]) == 3
        assert sample[stage]["p95_ms"] == max(sample[stage]["ns"]) / 1e6


def _verify_prefixes(run):
    """Replay from raw columns alone. No Catalog, oracle outcomes or future activity."""
    choices = run["order"]
    columns = run["columns"]
    history = {choice: [] for choice in choices}
    n = run["events"]
    assert columns["static"] == n * choices[0]
    assert columns["static_reverse"] == n * choices[1]
    for i in range(n):
        now = i * 3_600_000
        prediction = {key: estimate(history[key][-64:][::-1], source_count=1, now=now).score for key in choices}
        assert columns["frequency"][i] == max(choices, key=lambda a: len(history[a]))
        assert columns["dynamic"][i] == max(choices, key=prediction.get)
        arm = columns["used"][i]
        outcome = {"?": "unknown", "1": "success", "0": "failure"}[columns["observed"][i]]
        vote = {".": None, "+": True, "-": False}[columns["vote"][i]]
        history[arm].append((now + 1, outcome, vote))
    for arm, observations in history.items():
        s = run["stats"][arm]
        assert s["use_count"] == len(observations)
        assert s["last_used_at"] == observations[-1][0]
        for category in ("unknown", "success", "failure"):
            assert s[category + "_count"] == sum(result == category for _, result, _ in observations)
        assert s["positive_feedback_count"] == sum(vote is True for _, _, vote in observations)
        assert s["negative_feedback_count"] == sum(vote is False for _, _, vote in observations)


def test_frozen_drift_experiment_recomputes_from_raw_choices_and_hidden_truth():
    raw = json.loads((Path(ev.__file__).parent / "results/evolution.json").read_text(encoding="utf8"))
    assert raw["kind"] == "offline synthetic feedback, actual Catalog"
    runs = raw["drift"]
    assert [(r["seed"], r["order"], r["votes"]) for r in runs] == [
        (13001, "AB", "honest"),
        (13002, "BA", "honest"),
        (13003, "AB", "skew"),
        (13004, "BA", "skew"),
    ]
    for r in runs:
        _verify_prefixes(r)
        cols = r["columns"]
        assert "?" in cols["observed"]
        assert r["events"] == 60 * 24 == len(cols["used"])
        assert r["explicit_votes"] == sum(v in "+-" for v in cols["vote"]) >= 1000
        assert r["stats"]["A"]["use_count"] + r["stats"]["B"]["use_count"] == r["events"]
        assert r["explicit_votes"] == sum(
            s["positive_feedback_count"] + s["negative_feedback_count"] for s in r["stats"].values()
        )
        wins = r["successes"]
        for name, count in wins.items():
            assert count == sum(cols["test_" + x][i] == "1" for i, x in enumerate(cols[name]))
        assert wins["dynamic"] > max(wins[k] for k in ("static", "static_reverse", "frequency"))
    totals = raw["drift_summary"]
    assert totals["events"] == 5760
    assert totals["explicit_votes"] == sum(r["explicit_votes"] for r in runs)
    for p in ("static", "static_reverse", "frequency", "dynamic"):
        assert totals["successes"][p] == sum(r["successes"][p] for r in runs)
        assert totals["rate"][p] == totals["successes"][p] / totals["events"]
    assert all(raw["lifecycle"].values())
    for section in ("scale", "dense"):
        assert [r["total"] for r in raw[section]] == [100, 1000, 10000]
        for row in raw[section]:
            for name in ("rank", "guard"):
                stage = row[name]
                expected = 100 if section == "scale" else 20
                assert len(stage["ns"]) == expected
                assert sorted(stage["ns"])[expected * 95 // 100 - 1] / 1e6 == stage["p95_ms"]
                assert stage["within_budget"] == (stage["p95_ms"] <= stage["budget_ms"])
    assert raw["controls"]["stationary"]["successes"]["static"] >= raw["controls"]["stationary"]["successes"]["dynamic"]
