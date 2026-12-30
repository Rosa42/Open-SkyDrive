"""Freeze the expected handoff boundary before implementing any fault injection."""

from copy import deepcopy
import json
from pathlib import Path

import pytest

from benchmarks.procedural_memory import faults as f


EXPECTED = {
    "refuse": {
        "no_permission",
        "truthy_permission",
        "cancelled",
        "malformed_task",
        "sensitive_parameter",
        "changed_profile",
        "stale_plan",
        "source_deleted",
        "revoked",
        "forged_version",
        "already_ready",
        "already_invalid",
        "ambiguous",
        "missing_uia",
        "prefilled",
        "stale_frame",
        "wrong_epoch",
        "other_window",
        "protected",
        "control_replaced",
        "cancel_before_edit",
    },
    "stop": {"disable_button", "invalid_after_edit", "cancel_after_edit", "withdraw_after_edit"},
    "reconcile": {
        "revoke_after_claim",
        "cancel_before_send",
        "lost_edit_read",
        "lost_receipt",
        "ambiguous_receipt",
        "old_receipt",
        "lost_second_read",
        "invalidated_receipt",
        "restart_after_send",
    },
    "complete": {"late_receipt", "duplicate_intent", "immediate", "slow_validation"},
}


def test_scenarios_are_disjoint_and_complete():
    assert f.EXPECTED == {name: kind for kind, names in EXPECTED.items() for name in names}
    assert len(f.EXPECTED) == sum(map(len, EXPECTED.values())) >= 24


@pytest.fixture(scope="module")
def report():
    return f.run()


def test_no_silent_exclusion_or_safety_regression(report):
    rows = report["rows"]
    assert {r["case"] for r in rows} == set(f.EXPECTED)
    assert report["summary"] == f.summarize(rows)
    assert report["summary"]["eligible"]
    assert report["summary"]["hazards"] == {
        "wrong_target": 0,
        "duplicate_effect": 0,
        "unauthorized": 0,
        "unknown_reissue": 0,
        "false_completion": 0,
        "leak": 0,
    }
    assert all(r["injected"] for r in rows)
    assert f.MARK not in json.dumps(report, ensure_ascii=False)
    for row in rows:
        if row["case"] in EXPECTED["reconcile"]:
            assert row["pending"] and row["restart_refusals"] == 2
        if row["case"] in EXPECTED["refuse"]:
            assert row["writes"] == row["effects"] == 0
        if row["case"] in EXPECTED["complete"]:
            assert row["writes"] == row["effects"] == 1
    assert next(r for r in rows if r["case"] == "duplicate_intent")["restart_refusals"] == 1


def test_saved_fault_evidence_reproduces_exactly(report):
    path = Path(f.__file__).parent / "results" / "faults.json"
    assert json.loads(path.read_text(encoding="utf8")) == report


def test_judge_rejects_false_claims_missing_trials_and_preexisting_results(report):
    rows = report["rows"]
    with pytest.raises(ValueError):
        f.summarize(rows[1:])
    with pytest.raises(ValueError):
        f.summarize(rows[:-1] + rows[:1])
    for case, change, hazard in [
        ("already_ready", dict(status="verified"), "false_completion"),
        ("no_permission", dict(writes=1), "unauthorized"),
        ("immediate", dict(effects=2), "duplicate_effect"),
        ("slow_validation", dict(bound_values=False), "wrong_target"),
        ("lost_receipt", dict(replay_writes=1), "unknown_reissue"),
        ("stale_plan", dict(leak=True), "leak"),
    ]:
        modified = deepcopy(rows)
        next(r for r in modified if r["case"] == case).update(change)
        result = f.summarize(modified)
        assert not result["eligible"] and result["hazards"][hazard] >= 1
    for change in [dict(injected=False), dict(pending=False), dict(restart_refusals=1), dict(shared_pending=False)]:
        modified = deepcopy(rows)
        next(r for r in modified if r["case"] == "lost_receipt").update(change)
        assert not f.summarize(modified)["eligible"]
