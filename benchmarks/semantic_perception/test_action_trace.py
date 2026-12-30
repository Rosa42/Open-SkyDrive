"""Synthetic controls. No game, models or browser required."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

if __package__:
    from .action_trace import Transport, validate, verify
else:
    from action_trace import Transport, validate, verify


def decision(event="cue_choice", choice="0", scope=((("Apply", "z", "Apply", ""),), "")):
    return dict(
        event=event,
        decision_id=1,
        decision_event=event,
        scope=scope,
        selection=choice,
        menu={choice: "Confirmed", "wait": "Wait"},
        route="zeroshot",
        review=False,
        confidence=0.93,
    )


def sample(grant, commands):
    ledger = Transport()
    controller = SimpleNamespace(speech=SimpleNamespace(revision=5))
    events = [dict(event="start"), grant]
    for i, cmd in enumerate(commands):
        controller.proposed = dict(grant=grant) if ledger.held is None else None
        controller.latest = dict(seq=i, ms=i * 100, expires_ms=i * 100 + 80, epoch=1)
        proof = ledger.propose(controller, cmd)
        events.append(dict(event="proposed", command=cmd, seq=i, **proof))
        events.append(
            dict(
                event="sent",
                seq=i,
                dispatch_ms=i * 100 + 40,
                op=cmd["op"],
                **{k: proof[k] for k in ("decision_id", "proposal_id", "command_sha256")},
            )
        )
        ledger.receipt(controller, cmd["op"], True)
    return json.loads(json.dumps(events))


def cue():
    return dict(op="press", value="z", source="cue")


@pytest.mark.parametrize("op", ["click", "drag"])
def test_comparison_surface_and_measured_points_cannot_be_reused(op):
    a, b = [12, 18, 46, 72], [89, 25, 100, 102]
    scope = [1, op, a if op == "click" else (a, b), None, None, 4]
    grant = decision("comparison_choice", op, scope)
    command = dict(op=op, source="comparison", generation=4, points=[[29, 45]] + ([[94, 63]] if op == "drag" else []))
    assert verify(sample(grant, [command]))["sent"]["first_use"] == 1
    legacy = decision("comparison_choice", op, scope[:5])
    validate(legacy, {k: v for k, v in command.items() if k != "generation"})
    for alt in (dict(generation=3), dict(points=[[29, 44]]), dict(points=command["points"] * 2)):
        with pytest.raises(ValueError):
            validate(grant, dict(command, **alt))


def test_field_authorization_is_specific_to_the_current_value_and_row():
    grant = decision("field_choice", "apply", ["copy", "Size", 4, "copy size", 6, "Elm", "52", ""])
    cmd = dict(op="type", source="field", row="Elm", column="Size", value="52", instruction=4)
    validate(grant, cmd)
    for alt in (dict(row="Fir"), dict(value="82"), dict(instruction=13)):
        with pytest.raises(ValueError):
            validate(grant, dict(cmd, **alt))


def test_reuse_denials_and_standing_conditions_are_distinguished():
    rows = sample(decision(), [cue(), cue()])
    assert verify(rows)["sent"] == {"first_use": 1, "reused": 1}
    rows[-1].update(event="denied", reason="intermission")
    assert verify(rows)["sent"] == {"first_use": 1}
    rows = sample(decision("contact_choice", "respond", "one visible label"), [dict(cue(), source="contact")])
    rows[0], rows[1] = rows[1], rows[0]
    assert verify(rows)["sent"] == {"standing": 1}


@pytest.mark.parametrize(
    "index,change",
    [
        (1, dict(review=True)),
        (1, dict(confidence=0.2)),
        (1, dict(route="mock")),
        (1, dict(selection="wait")),
        (1, dict(event="decision")),
        (1, dict(scope=["other"])),
        (2, dict(decision_id=2)),
        (2, dict(command=dict(cue(), value="q"))),
        (2, dict(revision=-1)),
        (3, dict(seq=9)),
        (3, dict(proposal_id=2)),
        (3, dict(op="click")),
        (3, dict(dispatch_ms=90)),
    ],
)
def test_invalid_chains_cannot_validate(index, change):
    events = sample(decision(), [cue()])
    events[index].update(change)
    with pytest.raises(ValueError):
        verify(events)


def test_no_wrong_binding_even_before_logging():
    for grant, cmd in (
        (decision(), dict(cue(), value="b")),
        (decision("event_choice", "respond", ["z", "open"]), dict(cue(), source="visual_event", label="close")),
        (
            decision("path_choice", "curve", [("curve", "Confirmed")]),
            dict(op="drag", source="connection", shape="line"),
        ),
        (decision("match_decision", "pick", (11, 9, 167)), dict(op="click", source="recall", target=8)),
    ):
        with pytest.raises(ValueError):
            validate(grant, cmd)


def test_continuation_requires_same_decision_epoch_and_revision():
    rows = sample(
        decision("tracking_choice", "follow", ("visible", "west", "cue")),
        [
            dict(op="follow", source="matched_text", target=4, label="west", points=[[10, 21]]),
            dict(op="move", points=[[15, 25]]),
            dict(op="release", reason="reset"),
        ],
    )
    rows[-2]["epoch"] += 1
    assert verify(rows)["sent"] == {"first_use": 1, "continuation": 1, "release": 1}
    for key in ("epoch", "revision"):
        altered = deepcopy(rows)
        altered[4][key] += 1
        with pytest.raises(ValueError, match="old_hold"):
            verify(altered)
    with pytest.raises(ValueError, match="missing_receipt"):
        verify(rows[:-1])


def test_planner_must_preserve_actual_selection():
    grant = decision("decision", "option-1", (2, 10, 0))
    item = dict(id="option-1", op="click", target=5)
    grant.update(menu=[item], action=item)
    validate(grant, dict(item, points=[[20, 30]]))
    with pytest.raises(ValueError):
        validate(grant, dict(item, target=6))


def test_terminal_follow_requires_exactly_one_safety_release_in_new_runs():
    rows = sample(
        decision("tracking_choice", "follow", ("visible", "west", "cue")),
        [dict(op="follow", source="matched_text", target=4, label="west", points=[[20, 20]])],
    )
    assert verify(rows)["missing_release"]
    with pytest.raises(ValueError, match="missing_safety_release"):
        verify(rows, require_release=True)
    row = dict(event="safety_release", decision_id=1, reason="end")
    assert verify(rows + [row], require_release=True)["safety_releases"] == 1
    with pytest.raises(ValueError, match="invalid_safety_release"):
        verify(rows + [row, row], require_release=True)


@pytest.mark.parametrize("op", ["move", "release"])
def test_denied_continuation_requires_safety_release_before_next_action(op):
    hold = dict(op="follow", source="matched_text", target=4, label="west", points=[[20, 20]])
    grant = decision("tracking_choice", "follow", ("visible", "west", "cue"))
    rows = sample(
        grant, [hold, dict(op=op)] + ([dict(op="release")] if op == "move" else []) + [hold, dict(op="release")]
    )
    rows[5].update(event="denied", reason="expired")
    if op == "move":
        rows = rows[:6] + rows[8:]
        for e in rows[6:]:
            e["proposal_id"] -= 1
    assert not verify(rows)["missing_release"]  # v1 has no record of the fallback
    with pytest.raises(ValueError, match="missing_safety_release"):
        verify(rows, require_release=True)
    rows.insert(6, dict(event="safety_release", decision_id=1, reason="denied"))
    assert verify(rows, require_release=True)["safety_releases"] == 1
    rows[6]["reason"] = "end"
    with pytest.raises(ValueError, match="invalid_safety_release"):
        verify(rows, require_release=True)
