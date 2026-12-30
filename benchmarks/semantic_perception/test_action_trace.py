"""Synthetic controls. No game, models or browser required."""

from copy import deepcopy
import json
from types import SimpleNamespace

import pytest

if __package__:
    from .action_trace import Transport, _digest, validate, verify
else:
    from action_trace import Transport, _digest, validate, verify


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
    controller = SimpleNamespace(speech=SimpleNamespace(revision=5, ready=True))
    events = [dict(event="start"), grant]
    for i, cmd in enumerate(commands):
        controller.proposed = dict(grant=grant) if ledger.held is None else None
        controller.latest = dict(seq=i, ms=i * 100, expires_ms=i * 100 + 80, epoch=1)
        if cmd.get("source") == "comparison" and cmd["op"] == "click":
            # Geometry-only fixture. test_cycle exercises the live observer.
            window = SimpleNamespace(current=lambda scope, *_: scope == grant["scope"])
            controller.analogies = SimpleNamespace(click_window=window)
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


def _allocation(role="select", partial=True):
    member, cell = (None, None) if role == "confirm" else (3, [2, 0])
    scope = (7, 1, role, member, cell, [12, 8, 18, 22], 5, partial)
    grant = decision("slot_choice", role, scope)
    command = dict(
        source="allocation", op="click", role=role, member=member, cell=cell, version=7,
        points=[[15, 15]], speech_revision=5, partial=partial,
    )
    return grant, command


@pytest.mark.parametrize("role,partial", [
    ("select", True), ("assign", True), ("select", False), ("assign", False), ("confirm", False),
])
def test_all_allocation_actions_bind_epoch_and_speech_at_proposal_and_replay(role, partial):
    grant, cmd = _allocation(role, partial)
    rows = sample(grant, [cmd])
    assert verify(rows, require_allocation_scope=True)["sent"] == {"first_use": 1}
    for key in ("epoch", "revision"):
        changed = deepcopy(rows)
        changed[2][key] += 1
        with pytest.raises(ValueError, match="wrong_slot_" + key):
            verify(changed, require_allocation_scope=True)
    for epoch, revision, ready in [(2, 5, True), (1, 6, True), (1, 5, False)]:
        controller = SimpleNamespace(
            latest=dict(epoch=epoch, ms=100, expires_ms=200), proposed=dict(grant=grant),
            speech=SimpleNamespace(revision=revision, ready=ready),
        )
        with pytest.raises(ValueError):
            Transport().propose(controller, cmd)


def test_partial_confirmation_and_malformed_or_downgraded_allocation_grants_are_rejected():
    with pytest.raises(ValueError, match="partial_confirmation"):
        validate(*_allocation("confirm", True))
    grant, cmd = _allocation()
    for rev, partial in [(True, True), (-1, True), (5.0, True), (5, 1), (5, None)]:
        bad = dict(grant, scope=(*grant["scope"][:6], rev, partial))
        with pytest.raises(ValueError):
            validate(bad, dict(cmd, speech_revision=rev, partial=partial))
    for change in [dict(partial=False), dict(partial=1), dict(speech_revision=6), dict(speech_revision=5.0)]:
        with pytest.raises(ValueError):
            validate(grant, dict(cmd, **change))
    for key in ("speech_revision", "partial"):
        with pytest.raises(ValueError):
            validate(grant, {k: v for k, v in cmd.items() if k != key})
    with pytest.raises(ValueError):
        validate(dict(grant, scope=grant["scope"][:6]), cmd, require_allocation_scope=False)


def test_only_archived_v1_to_v3_accept_six_field_allocation_scopes():
    grant, cmd = _allocation("assign", False)
    events = sample(grant, [cmd])
    _, recorded, proposal, sent = events
    recorded["scope"] = recorded["scope"][:6]
    proposal["scope_sha256"] = _digest(recorded["scope"])
    for name in ("speech_revision", "partial"):
        del proposal["command"][name]
    proposal["command_sha256"] = sent["command_sha256"] = _digest(proposal["command"])
    for version in (1, 2, 3):
        report = verify(events, require_release=version >= 2, require_association_scope=version >= 3)
        assert report["sent"] == {"first_use": 1}
    with pytest.raises(ValueError, match="wrong_slot_scope"):
        validate(recorded, proposal["command"])
    with pytest.raises(ValueError, match="wrong_slot_scope"):
        verify(events, require_allocation_scope=True)


def association():
    offer = dict(
        source="association",
        key="tray",
        value="paper",
        point=[10, 6],
        box=[4, 2, 16, 10],
        complete=True,
        epoch=1,
        version=7,
        revision=0,
        speech_revision=5,
    )
    grant = decision("association_choice", "select", ("association", "tray", "paper", None, None, 1, 7, 0, 5))
    cmd = dict(op="click", source="association", points=[[10, 6]], evidence_record=offer)
    controller = SimpleNamespace(
        proposed=dict(grant=grant, association=offer),
        latest=dict(seq=10, ms=100, expires_ms=200, epoch=1),
        speech=SimpleNamespace(revision=5, ready=True),
        associations=SimpleNamespace(
            suspended=False,
            offer=offer,
            memory=SimpleNamespace(version=7, revision=0, current={"tray": "paper"}, answered=set()),
        ),
    )
    return controller, grant, cmd


def association_chain():
    controller, grant, cmd = association()
    proof = Transport().propose(controller, cmd)
    receipt = {k: proof[k] for k in ("decision_id", "proposal_id", "command_sha256")}
    events = [
        dict(event="start"),
        dict(event="learn", seq=1, epoch=1, version=7, revision=0),
        grant,
        dict(event="proposed", command=cmd, seq=10, **proof),
        dict(event="sent", seq=10, dispatch_ms=115, op="click", **receipt),
    ]
    return json.loads(json.dumps(events))


def test_association_grant_binds_evidence_and_point_not_a_historical_target():
    _, grant, command = association()
    validate(grant, command)
    item = command["evidence_record"]
    for change in (
        dict(epoch=2),
        dict(version=8),
        dict(revision=1),
        dict(revision=False),
        dict(speech_revision=6),
        dict(complete=False),
        dict(source="symbol"),
        dict(observed_value="other"),
        dict(criterion="other"),
        dict(point=[11, 6]),
        dict(box=[40, 50, 52, 56]),
    ):
        with pytest.raises(ValueError):
            validate(grant, dict(command, evidence_record=dict(item, **change)))
    with pytest.raises(ValueError):
        validate(grant, dict(command, points=[[9, 6]]))
    with pytest.raises(ValueError):
        validate(dict(grant, scope=grant["scope"][:5]), command)
    # A new location is valid only with the corresponding fresh observation.
    moved = dict(item, box=[20, 4, 36, 26], point=[28, 15])
    validate(grant, dict(command, evidence_record=moved, points=[[28, 15]]))


@pytest.mark.parametrize(
    "fault", ["epoch", "version", "revision", "speech", "busy", "value", "answered", "checking", "moved"]
)
def test_live_transport_rejects_pairwise_consistent_but_withdrawn_evidence(fault):
    controller, _, cmd = association()
    facts = controller.associations.memory
    if fault == "epoch":
        controller.latest["epoch"] += 1
    if fault == "version":
        facts.version += 1
    if fault == "revision":
        facts.revision += 1
    if fault == "speech":
        controller.speech.revision += 1
    if fault == "busy":
        controller.speech.ready = False
    if fault == "value":
        facts.current["tray"] = None
    if fault == "answered":
        facts.answered.add("tray")
    if fault == "checking":
        controller.associations.pending = object()
    if fault == "moved":
        cmd["evidence_record"] = dict(cmd["evidence_record"], point=[20, 6], box=[14, 2, 26, 10])
        cmd["points"] = [[20, 6]]
    with pytest.raises(ValueError):
        Transport().propose(controller, cmd)


def test_association_audit_replays_state_instead_of_only_checking_digests():
    chain = association_chain()
    assert verify(chain, require_association_scope=True)["sent"] == {"first_use": 1}
    for event, version, revision in (("learn", 9, 0), ("relation_update", 7, 1), ("relation_gap", 8, 1)):
        rows = deepcopy(chain)
        rows.insert(3, dict(event=event, seq=9, epoch=1, version=version, revision=revision))
        with pytest.raises(ValueError):
            verify(rows, require_association_scope=True)
    for field in ("epoch", "revision"):
        rows = deepcopy(chain)
        rows[3][field] += 1
        with pytest.raises(ValueError):
            verify(rows, require_association_scope=True)
    with pytest.raises(ValueError):
        verify(chain[:1] + chain[2:], require_association_scope=True)
    swapped = deepcopy(chain)
    swapped[1], swapped[2] = swapped[2], swapped[1]
    with pytest.raises(ValueError):
        verify(swapped, require_association_scope=True)


def test_replaying_an_older_snapshot_cannot_restore_a_withdrawn_grant():
    rows = association_chain()
    rows.insert(3, dict(event="relation_update", seq=8, epoch=1, version=7, revision=1))
    rows.insert(4, dict(event="relation_update", seq=9, epoch=1, version=7, revision=0))
    with pytest.raises(ValueError):
        verify(rows, require_association_scope=True)


def test_association_key_consumed_only_after_dispatch_and_until_fresh_learning():
    rows = association_chain()
    proposal, sent = rows[-2:]
    rows.extend([dict(proposal, seq=11, proposal_id=2), dict(sent, seq=11, proposal_id=2)])
    with pytest.raises(ValueError):
        verify(rows, require_association_scope=True)
    rows[4] = dict(sent, event="denied", reason="expired")
    assert verify(rows, require_association_scope=True)["sent"] == {"first_use": 1}


@pytest.mark.parametrize("event,version", [("relation_suspend", 7), ("relation_retire", 8)])
def test_withdrawal_prevents_use_of_either_a_preexisting_or_a_late_model_result(event, version):
    for index in [2,3,4]:
        chain = association_chain()
        chain.insert(index, dict(event=event, seq=9, epoch=1, version=version, revision=0))
        with pytest.raises(ValueError):
            verify(chain, require_association_scope=True)


def test_retired_relation_requires_new_learning_above_the_withdrawal_version():
    chain = association_chain()
    retired = dict(event="relation_retire", seq=5, epoch=1, version=8, revision=0)
    for stale in (dict(retired, version=7), dict(retired, revision=1), dict(retired, seq=0)):
        with pytest.raises(ValueError):
            verify([*chain[:2], stale], require_association_scope=True)
    for v in [7,8]:
        with pytest.raises(ValueError):
            verify([*chain[:2], retired, dict(chain[1], seq=6,version=v)], require_association_scope=True)
    for event in ("relation_gap", "relation_update"):
        with pytest.raises(ValueError):
            verify([*chain[:2], retired,dict(retired, event=event,seq=6),*chain[2:]], require_association_scope=True)
    grant, proposal, sent = chain[2:]
    grant["scope"][6] = proposal["command"]["evidence_record"]["version"] = 9
    proposal["scope_sha256"] = _digest(grant["scope"])
    proposal["command_sha256"] = sent["command_sha256"] = _digest(proposal["command"])
    revived = [*chain[:2],dict(retired,event="relation_suspend",version=7,seq=3),retired,
               dict(chain[1],seq=6,version=9),grant,proposal,sent]
    assert verify(revived,require_association_scope=True)["sent"] == {"first_use":1}


def test_live_transport_rechecks_suspended_and_missing_current_offers():
    c,grant,cmd = association()
    for c.associations.suspended, c.associations.offer in [(True,cmd["evidence_record"]), (False,None)]:
        with pytest.raises(ValueError,match="withdrawn_association"):
            Transport().propose(c,cmd)


def test_new_grant_after_gap_and_amendment_binds_current_semantics():
    rows = association_chain()
    controller, grant, cmd = association()
    grant.update(decision_id=2, scope=("association", "tray", "paper", None, None, 1, 10, 2, 8))
    cmd["evidence_record"].update(version=10, revision=2, speech_revision=8)
    controller.associations.memory.version = 10
    controller.associations.memory.revision = 2
    controller.speech.revision = 8
    proof = Transport().propose(controller, cmd)
    rows += [
        dict(event="learn", epoch=1, version=9, revision=0, seq=11),
        dict(event="relation_gap", epoch=1, version=10, revision=1, seq=12),
        dict(event="relation_update", epoch=1, version=10, revision=2, seq=13),
        grant,
        dict(proof, event="proposed", seq=14, proposal_id=2, command=cmd),
        dict(rows[-1], seq=14, proposal_id=2, decision_id=2, command_sha256=proof["command_sha256"]),
    ]
    assert verify(rows, require_association_scope=True)["sent"] == {"first_use": 2}


@pytest.mark.parametrize("width", [3, 5])
def test_historical_association_audit_is_not_live_permission(width):
    start, _, grant, proposal, sent = association_chain()
    grant["scope"] = grant["scope"][:width]
    item = proposal["command"]["evidence_record"]
    for k in ("epoch", "speech_revision", "complete"):
        del item[k]
    proposal["scope_sha256"] = _digest(grant["scope"])
    proposal["command_sha256"] = sent["command_sha256"] = _digest(proposal["command"])
    rows = [start, grant, proposal, sent]
    for release in (False, True):
        assert verify(rows, require_release=release)["sent"] == {"first_use": 1}
    with pytest.raises(ValueError):
        verify(rows, require_association_scope=True)
    with pytest.raises(ValueError):
        validate(grant, proposal["command"])


@pytest.mark.parametrize("op", ["click", "drag"])
def test_comparison_surface_and_measured_points_cannot_be_reused(op):
    a, b = [12, 18, 46, 72], [89, 25, 100, 102]
    generation = 0 if op == "click" else 4
    scope = [1, op, a if op == "click" else (a, b), None, None, generation]
    grant = decision("comparison_choice", op, scope)
    if op == "click":
        grant["speech_revision"] = 5
    command = dict(op=op, source="comparison", generation=generation, points=[[29, 45]] + ([[94, 63]] if op == "drag" else []))
    assert verify(sample(grant, [command]))["sent"]["first_use"] == 1
    if op == "click":
        history = sample(grant,[command])
        del history[1]["speech_revision"]
        assert verify(history)["sent"]["first_use"] == 1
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
