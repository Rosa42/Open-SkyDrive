"""Sensitivity checks on the same four frozen streams as T015-C2."""

import json

import pytest

from benchmarks.procedural_memory import feedback_sensitivity as analysis


@pytest.fixture(scope="module")
def runs():
    return json.loads(analysis.SOURCE.read_text(encoding="utf8"))["drift"]


def test_replay_matches_catalog_choices_and_final_score_components(runs):
    for run in runs:
        replay = analysis.replay(run)
        assert replay["choices"] == run["columns"]["dynamic"]
        assert replay["wins"] == run["successes"]["dynamic"]
        assert replay["votes"] == run["explicit_votes"]
        assert replay["unknown"] == run["columns"]["observed"].count("?")
        for arm in "AB":
            assert replay["final"][arm] == run["stats"][arm]["explanation"]


def test_shared_unseen_results_cannot_affect_ranking(runs):
    run = runs[0]
    cols = run["columns"] | {"test_A": "0" * run["events"], "test_B": "0" * run["events"]}
    replay = analysis.replay(run | {"columns": cols})
    assert replay["choices"] == run["columns"]["dynamic"]
    assert replay["wins"] == 0


def test_vote_and_missingness_interventions_preserve_the_other_masks(runs):
    run = runs[0]
    original = analysis.replay(run)
    assert original["unknown_votes"] > 0
    unknown = analysis.replay(run, condition="no_unknown_votes")
    assert unknown["unknown"] == original["unknown"]
    assert unknown["unknown_votes"] == 0
    assert unknown["votes"] == original["votes"] - original["unknown_votes"]
    for arm in "AB":
        existing = analysis.replay(run, condition=f"skew_{arm}")
        assert existing["votes"] == original["votes"]
        assert existing["unknown_votes"] == original["unknown_votes"]
        full = analysis.replay(run, condition=f"all_{arm}")
        assert full["votes"] == run["events"]
        assert full["unknown_votes"] == original["unknown"]
        assert full["max_abs_vote_adjustment"] <= 0.05
    none = analysis.replay(run, condition="none")
    assert none["votes"] == none["max_abs_vote_adjustment"] == 0
    complete = analysis.replay(run, condition="resolve_missing")
    assert complete["unknown"] == 0 and complete["votes"] == original["votes"]


def test_closed_loop_never_updates_from_the_unselected_arm_or_current_result(runs):
    run = runs[0]
    for policy in ("static", "frequency", "dynamic"):
        live = analysis.replay(run, closed=True, policy=policy)
        assert live["choices"][0] == run["order"][0]
        cols = dict(run["columns"])
        for arm in "AB":
            # Changing every unselected outcome must leave decisions and scores invariant.
            cols["test_" + arm] = "".join(
                value if selected == arm else str(1 - int(value))
                for value, selected in zip(cols["test_" + arm], live["choices"])
            )
        cols["used"] = "B" * run["events"]
        assert analysis.replay(run | {"columns": cols}, closed=True, policy=policy) == live
        # The result at i cannot influence the choice at i.
        i = 117
        arm = live["choices"][i]
        key = "test_" + arm
        s = cols[key]
        cols[key] = s[:i] + str(1 - int(s[i])) + s[i + 1 :]
        assert (
            analysis.replay(run | {"columns": cols}, closed=True, policy=policy)["choices"][: i + 1]
            == live["choices"][: i + 1]
        )
    assert analysis.replay(run, closed=True, policy="frequency")["choices"] == run["columns"]["static"]


def test_committed_results_rebuild_exactly_and_include_transition_penalty(runs):
    report = analysis.report(runs)
    expected = json.loads(analysis.SOURCE.with_name("feedback_sensitivity.json").read_text(encoding="utf8"))
    assert report == expected
    total = report["shared"]["original"]["total"]
    assert total["events"] == 5760 and total["wins"] == 4986
    assert total["switch_day_events"] == 384 and total["switch_day_wins"] == 197
    assert total["switch_day_wins"] < report["shared"]["frequency"]["total"]["switch_day_wins"]
    for section in ("shared", "closed"):
        reference = report[section]["original"]["total"]
        for row in report[section].values():
            item = row["total"]
            assert item["wins"] - reference["wins"] == item["gained"] - item["lost"]
            assert item["gained"] + item["lost"] <= item["changed"]
            assert item["wins"] == sum(r["wins"] for r in row["seeds"])
        assert {"static", "static_reverse", "frequency", "original", "none", "no_unknown_votes"} <= report[
            section
        ].keys()
