import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import numpy as np

if __package__:
    from . import agent, slot_actions, slot_rules
    from .test_slot_dispatch import make, sample, state
    from .test_action_trace import decision, sample as receipts, verify, validate
else:
    import agent
    import slot_actions
    import slot_rules
    from test_slot_dispatch import make, sample, state
    from test_action_trace import decision, sample as receipts, verify, validate


ORDER = "Select a slot for each delivery, then ✓ when finished."
TEXT = ORDER + " Sort chronologically."


def test_local_clause_requires_positive_verbatim_authority():
    with patch.object(slot_actions, "_complete", return_value=json.dumps(dict(clause=ORDER))) as extract:
        assert slot_actions.extract("Move the pointer to a ruler.") is None
        assert slot_actions.extract("Never select a slot. Sort chronologically.") is None
        extract.assert_not_called()
        plan = slot_actions.extract(TEXT)
        assert plan["confirm"] and plan["clause"] == ORDER
        assert set(extract.call_args.args[0].schema["properties"]["clause"]["enum"]) == {ORDER[:-1], ""}
        assert not slot_actions.extract("Pick an empty position. Sort chronologically.")


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        (ORDER, "Select a slot"),
        (ORDER, "Select a slot for each delivery"),
        ("Choose a slot only after approval.", "Choose a slot"),
        ("Only a reviewer may select a position.", "select a position"),
        ("An example follows: select a slot.", "select a slot."),
        ("Choose a slot, then ✓ after approval.", "Choose a slot, then ✓ after approval."),
        ("Select an empty position. Choose any slot.", "Select an empty position."),
    ],
)
def test_the_model_cannot_remove_conditions_or_borrow_another_commands_permission(source, quote):
    with patch.object(slot_actions, "_complete", return_value=json.dumps(dict(clause=quote))):
        assert slot_actions.extract(source + " Sort chronologically.") is None


@pytest.mark.parametrize(
    ("order", "confirm"),
    [
        ("Select a cell for each item", False),
        ("Choose a position in any lane, then ✓ when done", True),
        ("Select a cell for each item, then click ✔ once completed", True),
        ("Please choose an available space, then tap ✓ after finishing", True),
    ],
)
def test_completion_must_be_observable_from_the_placements(order, confirm):
    with patch.object(slot_actions, "_complete", return_value=json.dumps(dict(clause=order))):
        plan = slot_actions.extract("Tap Open once. 1. Sort chronologically.\n2. " + order + ".")
        assert plan["confirm"] is confirm


def test_unread_revision_invalidates_both_pending_and_active_plans():
    _, frame, grid, axes = make()
    slots = slot_actions.Slots(dict(slot_rules.extract(TEXT), clause=ORDER, confirm=True), lambda **kw: None)
    slots.session = object()
    slots.previous = "previous"
    slots.ingest(frame, dict(clauses=[], issues=["unresolved_revision"]))
    assert slots.previous is None and slots.session is None
    slots.ingest(sample(frame.image, 2), dict(grid=grid, axes=axes))
    assert slots.status == "unresolved_revision" and slots.session is None


def test_two_separate_grid_reads_after_recalled_observations_then_real_transport_check(monkeypatch):
    _, frame, grid, axes = make()
    seen = []

    def log(**kw):
        seen.append(kw)

    # Unlike the nearly identical office toolbar letters, these independently
    # textured tokens are visually distinct at the measured scale.
    rng = np.random.default_rng(421)
    for x, y, r, b in grid["members"]:
        frame.image[y:b, x:r] = rng.integers(0, 256, (b - y, r - x, 3), dtype=np.uint8)
    slots = slot_actions.Slots(dict(slot_rules.extract(TEXT), clause=ORDER, confirm=True), log)
    voice = SimpleNamespace(ready=True, sentences=[], revision=1)
    result = SimpleNamespace(route="zeroshot", confidence=0.85, choice="select", needs_review=False, latency_ms=1)
    ctrl = agent.Controller(TEXT, None, SimpleNamespace(choose=lambda *args: result), voice, log=log)
    ctrl.slots = slots
    monkeypatch.setattr(agent, "now", lambda: 660)
    ctrl.latest = dict(state(frame), phase="change", expires_ms=950)
    assert not ctrl._slots(frame.image, ctrl.latest)
    clauses = [
        dict(kind="request", subject=b, time=axes["times"][i // 2], tag=axes["tag_boxes"][i])
        for i, b in enumerate(grid["members"])
    ]
    for seq in [1, 2]:
        slots.ingest(sample(frame.image, seq), dict(clauses=clauses))
    reading = dict(grid=grid, axes=axes, mark=None)
    slots.ingest(sample(frame.image, 3), reading)
    assert not slots.session
    slots.ingest(sample(frame.image, 4), reading)
    assert slots.session, seen
    ctrl.latest = dict(state(sample(frame.image, 5)), phase="change", expires_ms=950)
    assert not ctrl._slots(frame.image, ctrl.latest)
    ctrl.jobs["slot"][0].result()
    action = ctrl._slots(frame.image, ctrl.latest)
    assert action["member"] == 0 and action["role"] == "select"
    validate(ctrl.proposed["grant"], action)
    assert not slots.session.pending
    ctrl.receipt(action, sent=False)
    assert not slots.session.pending
    action = ctrl._slots(frame.image, ctrl.latest)
    ctrl.receipt(action, sent=True)
    assert slots.session.pending
    ctrl.close()


def test_trace_rejects_swapped_cell_and_old_location():
    grant = decision("slot_choice", "assign", (11, 1, "assign", 2, [1, 0], [43, 50, 67, 70]))
    cmd = dict(op="click", source="allocation", role="assign", member=2, cell=[1, 0], version=11, points=[[55, 60]])
    trace = receipts(grant, [cmd])
    assert verify(trace)["sent"]["first_use"] == 1
    for changes in (dict(member=1), dict(role="select"), dict(cell=[0, 1]), dict(version=10), dict(points=[[44, 60]])):
        with pytest.raises(ValueError):
            validate(grant, dict(cmd, **changes))
    trace[2]["epoch"] += 1
    with pytest.raises(ValueError, match="wrong_slot_epoch"):
        verify(trace)
