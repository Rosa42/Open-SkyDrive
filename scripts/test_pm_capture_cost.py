"""Independent timing and truth checks. Only invisible, owned message windows."""

import json

import pytest

from benchmarks.procedural_memory import capture_cost as cost


@pytest.fixture(scope="module")
def report():
    return cost.run(pairs=4)


def test_clock_cutoff_and_one_to_one_scoring():
    key = ("invoke", 0, "valid")
    assert cost.matches([(*key, 100)], [(*key, 100), (*key, 101)]) == 1
    assert cost.matches([(*key, 100)], [(*key, 601)]) == 0
    assert cost.matches([(*key, 100)], [("invoke", 1, "valid", 110)]) == 0
    assert cost.matches([(*key, 100)], [(*key, 99)]) == 0
    assert cost.matches([(*key, 100), ("edit", 0, "idle", 101)], [("edit", 0, "idle", 102), (*key, 103)]) == 1
    assert not cost.compare(100, 105)["pause_and_investigate"]
    assert cost.compare(100, 105.01)["pause_and_investigate"]


def test_same_load_capture_on_and_off(report):
    timing = report["timing"]
    for arm in ("off", "on"):
        samples = timing[arm]["us"]
        assert samples["action"]["n"] == 12
        assert samples["invoke"]["n"] == 4
        assert samples["serial_episode"]["n"] == 4
        assert 0 < samples["action"]["p50"] <= samples["action"]["p95"]
        assert timing[arm]["cpu_ms"] >= 0 and timing[arm]["max_sampled_working_set_bytes"] > 0
    assert timing["orders"] == ["off/on", "on/off"] * 2
    assert "append" not in timing["off"]["us"]
    assert timing["on"]["us"]["append"]["n"] == 20
    assert timing["on"]["us"]["drain_layout_apply"]["n"] == 24
    assert timing["on"]["process_write_bytes"] > 0
    assert timing["on"]["max_drained_batch"] == 1
    serial = timing["compare"]["serial_episode"]
    assert serial["pause_and_investigate"] == (serial["on_p95_us"] > 1.05 * serial["off_p95_us"])


def test_fresh_store_and_batch_mining(report):
    batch = report["batch"]
    assert batch["sessions"] == 4 and batch["rows"] == 20
    assert batch["raw_callbacks"] == 24
    assert batch["quality"]["expected"] == batch["quality"]["matched"] == 8
    assert batch["quality"]["claimed"] == batch["quality"]["unknown"] == 8
    assert batch["quality"]["events_expected"] == batch["quality"]["events_matched"] == 20
    assert batch["available_after_last_close_ms"] >= batch["mining_ms"] > 0
    assert batch["after_mining_bytes"] >= batch["before_mining_bytes"] >= batch["empty_bytes"] > 0
    assert batch["draft_support"] == {"program": 4, "semantic": 4}
    assert batch["second_pass_processed"] == 0
    assert cost.CANARY not in json.dumps(report)
    assert report["privacy"]["persisted_canary_hits"] == 0


@pytest.mark.parametrize("mode", ["demo", "routine"])
def test_omissions_duplicates_boundaries_and_attribution(report, mode):
    cases = report["native_cases"][mode]
    assert cases["normal"]["quality"]["recall"] == cases["normal"]["quality"]["precision"] == 1
    assert cases["corrected"]["quality"]["matched"] == 3
    missing = cases["silent"]
    assert missing["quality"]["missed_without_gap"] == 0 and missing["gaps"] == 1
    assert [entry[:2] for entry in missing["saved"]][-2:] == [["state", "ready"], ["gap", "unknown"]]
    assert missing["actual_invokes"] == 1 and missing["saved_invokes"] == 0
    assert missing["quality"]["event_recall"] == 4 / 5
    assert cases["double_notice"]["quality"]["precision"] < 1
    assert cases["double_call"]["quality"]["precision"] == 1
    assert cases["double_call"]["actual_invokes"] == cases["double_call"]["saved_invokes"] == 2
    assert cases["pause"]["excluded_operations"] >= 1 and cases["pause"]["gaps"] == 1
    assert cases["other_window"]["excluded_operations"] == 2
    assert cases["other_window"]["quality"]["claimed"] == 2
    assert cases["merged_states"]["gaps"] == 1 and cases["overflow"]["gaps"] == 1
    for name in ("silent", "double_notice", "double_call", "pause", "merged_states", "overflow"):
        assert cases[name]["spans"] == []
    assert report["totals"]["supported"]["recall"] == 1
    assert report["totals"]["all_native"]["recall"] < 1
    assert report["totals"]["boundary_only"]["recall"] < report["totals"]["all_native"]["recall"]
    assert report["totals"]["all_native"]["unknown"] == report["totals"]["all_native"]["claimed"]
    assert report["totals"]["all_native"]["missed_without_gap"] == 0


def test_sqlite_comparators_do_not_change_production_settings(report):
    probes = report["cost_probes"]
    assert probes["no_storage"]["us"]["drain_layout_apply"]["n"] == 24
    assert probes["discarded_rows"] == 20 and "append" not in probes["no_storage"]["us"]
    assert probes["idle_us"]["drain_layout_apply"]["n"] == 4
    assert probes["idle_us"]["active_poll"]["n"] == 4
    assert probes["idle_rows"] == 0
    assert probes["sqlite"]["synchronous"] >= 2 and probes["sqlite"]["secure_delete"] == 1


def test_routine_copies_are_not_independent_and_symbolic_cases_are_separate(report):
    routine = report["routine"]
    assert routine["episodes_in_first"] == 2 and routine["first_drafts"] == []
    assert routine["second_support"] == {"program": 2, "semantic": 2}
    symbolic = report["symbolic_only"]
    assert symbolic["sequence_replay_rows"] == 1 and symbolic["reordered_status"] == "interrupted"
    assert symbolic["foreign_actor_drafts"] == [] and symbolic["unclosed_drafts"] == []
    assert report["privacy"]["password_rejected"] and report["privacy"]["withdrawal_rejected"]
