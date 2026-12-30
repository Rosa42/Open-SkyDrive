"""Local transport authorization. Standard-library only, usable in an independent audit."""

from __future__ import annotations

from collections import Counter
import hashlib
import json
import math
import re


# Model choice and dispatch are different events. In particular, a bound
# standing condition can be valid long before the event or its coordinates.
_ROUTES = {
    "field": ("field_choice", "apply", "type"),
    "completed_form": ("field_choice", "apply", "click"),
    "comparison": ("comparison_choice", None, None),
    "allocation": ("slot_choice", None, "click"),
    "symbol": ("association_choice", "select", "click"),
    "association": ("association_choice", "select", "click"),
    "visual_event": ("event_choice", "respond", "press"),
    "edit": ("edit_choice", None, None),
    "connection": ("path_choice", None, "drag"),
    "relation": ("referent_choice", "select", "click"),
    "matched_text": ("tracking_choice", "follow", "follow"),
    "recall": ("match_decision", "pick", "click"),
    "cue": ("cue_choice", None, "press"),
    "contact": ("contact_choice", "respond", "press"),
    "alignment": ("alignment_choice", "align", "drag"),
    "audio_match": ("sound_choice", "respond", "press"),
}
_STANDING = {"sound_choice", "alignment_choice", "contact_choice", "event_choice"}
_EVENTS = {v[0] for v in _ROUTES.values()} | {"decision"}


def _check(ok, reason):
    if not ok:
        raise ValueError(reason)


def _digest(value):
    raw = json.dumps(value, sort_keys=True, separators=(",", ":"), ensure_ascii=False, allow_nan=False)
    return hashlib.sha256(raw.encode("utf8")).hexdigest()


_RELATION = ("epoch", "version", "revision")
_ASSOCIATION = ("source", "key", "value", "observed_value", "criterion", *_RELATION, "speech_revision")


def association_scope(item):
    """Bind the semantic choice, including revisions, without freezing its location."""
    return tuple(item.get(k) for k in _ASSOCIATION)


def _indices(values, size):
    return isinstance(values, (list, tuple)) and len(values) == size and all(type(v) is int and v >= 0 for v in values)


def _recovery_current(scope, seq, epoch, revision, final):
    _check(
        scope[2][1] == epoch and scope[3] == revision and scope[6] < seq
        and final == (scope[4], scope[1]),
        "withdrawn_cue_recovery",
    )


def _validate_association(scope, command, item):
    expected = association_scope(item)
    _check(expected[0] == "association" and item.get("complete") is True, "incomplete_association")
    labels = expected[1:3] if expected[3:5] == (None, None) else expected[1:5]
    _check(all(isinstance(v, str) and v.strip() for v in labels), "wrong_evidence")
    _check(_indices(expected[5:], 4) and _indices(scope[5:], 4) and tuple(scope) == expected, "wrong_association_scope")
    box, point, clicks = item.get("box"), item.get("point"), command.get("points")
    _check(_indices(box, 4) and _indices(point, 2), "invalid_association_geometry")
    _check(
        box[0] <= point[0] < box[2]
        and box[1] <= point[1] < box[3]
        and clicks == [point]
        and _indices(clicks[0], 2),
        "wrong_association_point",
    )


def _slot_scope(scope):
    _check(isinstance(scope, (tuple, list)) and len(scope) == 8, "wrong_slot_scope")
    version, epoch, role, member, cell, box, revision, partial = scope
    _check(_indices((version, epoch, revision), 3) and type(partial) is bool, "wrong_slot_scope")
    _check(role in ("select", "assign", "confirm"), "wrong_slot_role")
    _check(_indices(box, 4) and box[0] < box[2] and box[1] < box[3], "wrong_slot_box")
    if role == "confirm":
        _check(not partial, "partial_confirmation")
        _check(member is None and cell is None, "wrong_slot")
    else:
        _check(_indices((member,), 1) and _indices(cell, 2), "wrong_slot")


def _slot_current(scope, epoch, revision):
    _check(_indices((epoch, revision), 2), "invalid_slot_version")
    _check(scope[1] == epoch, "wrong_slot_epoch")
    if len(scope) == 8:
        _check(scope[6] == revision, "wrong_slot_revision")


def validate(grant, command, *, require_association_scope=True, require_allocation_scope=True):
    """Reject missing choices, observers, review flags and mismatched action bindings."""
    _check(isinstance(grant, dict) and grant.get("review") is False, "missing_or_unapproved_decision")
    _check(re.fullmatch("zeroshot|expert:[0-4]", grant["route"]), "unknown_decider_route")
    _check(0.60 <= grant["confidence"] <= 1.0, "insufficient_confidence")
    choice, source, op = grant["selection"], command.get("source"), command["op"]
    event, scope = grant["decision_event"], grant["scope"]
    _check(choice not in ("wait", "observe") and scope is not None, "invalid_selection")
    if source is None:
        _check(event == "decision" and op != "observe", "wrong_planner_origin")
        item = grant["action"]
        _check(item in grant["menu"] and item["id"] == choice, "invalid_planner_choice")
        _check(item == {k: v for k, v in command.items() if k != "points"}, "changed_planner_action")
        return
    _check(source in _ROUTES and choice in grant["menu"], "invalid_choice")
    route, required, operation = _ROUTES[source]
    _check(event == route and (operation is None or op == operation), "decision_scope_mismatch")
    if required:
        _check(choice == required, "wrong_selection")
    if source in ("comparison", "edit"):
        _check(op in ("click", "drag") and choice == op, "wrong_operation")
    if source == "comparison":
        # Older five-field scopes predate visual surface generations.
        _check(len(scope) in (5, 6) and scope[1] == op, "wrong_comparison")
        if len(scope) == 6 or "generation" in command:
            _check(
                len(scope) == 6 and type(command.get("generation")) is int and scope[5] == command["generation"],
                "changed_surface",
            )
        boxes = [scope[2]] if op == "click" else scope[2]
        centers = [[(x + r) // 2, (y + b) // 2] for x, y, r, b in boxes]
        _check(command["points"] == centers and len(centers) == (1 if op == "click" else 2), "wrong_comparison_points")
    if source == "allocation":
        _check(isinstance(scope, (list, tuple)), "wrong_slot_scope")
        # Only historical traces may omit both fields. Mixing formats
        # must never downgrade an eight-field decision or its command.
        if require_allocation_scope or len(scope) != 6 or "partial" in command or "speech_revision" in command:
            _slot_scope(scope)
            _check(command.get("partial") is scope[7], "wrong_slot_partial")
            _check(
                type(command.get("speech_revision")) is int and command["speech_revision"] == scope[6],
                "wrong_slot_revision",
            )
            _check(_indices((command.get("version"),), 1), "wrong_slot")
            if scope[2] != "confirm":
                _check(_indices((command.get("member"),), 1) and _indices(command.get("cell"), 2), "wrong_slot")
        version, _, role, member, cell, (x, y, r, b) = scope[:6]
        _check(choice == role == command["role"] and role in ("select", "assign", "confirm"), "wrong_slot_role")
        _check((version, member, cell) == (command["version"], command["member"], command["cell"]), "wrong_slot")
        _check([tuple(p) for p in command["points"]] == [((x + r) // 2, (y + b) // 2)], "wrong_slot_point")
    if source == "cue":
        if len(scope) != 2 or "cue_recovery" in command or "cue_recovery" in grant:
            _check(
                len(scope) == 7 and command.get("cue_recovery") is True
                and isinstance(scope[1], str) and scope[1].strip()
                and isinstance(scope[2], (list, tuple)) and len(scope[2]) == 2
                and isinstance(scope[2][0], str) and scope[2][0]
                and _indices((scope[2][1], *scope[3:]), 5)
                and type(command.get("evidence")) is int and command["evidence"] == scope[5],
                "invalid_cue_recovery",
            )
        _check(choice.isdecimal() and int(choice) < len(scope[0]), "invalid_cue_slot")
        _check(scope[0][int(choice)][1].casefold() == command["value"].casefold(), "wrong_key")
    if source == "connection":
        _check(choice == command["shape"] and dict(scope).get(choice) == grant["menu"][choice], "wrong_path")
    if source == "relation":
        _check(scope == command["observation"]["prompt"], "changed_prompt")
    if source == "visual_event":
        _check(tuple(scope) == (command["value"], command["label"]), "wrong_event")
    if source == "recall":
        _check(scope[1] == command["target"], "wrong_recall")
    if source == "matched_text":
        _check(scope[1] == command["label"], "wrong_tracking_label")
    if source == "audio_match":
        _check(scope["key"].casefold() == command["value"].casefold(), "wrong_key")
    if source == "field":
        _check(scope[1] == command["column"] and scope[2] == command["instruction"], "wrong_field")
        # Original traces had column-wide grants for simple copies.
        if scope[0] == "adjust" or len(scope) > 5:
            _check(tuple(scope[5:7]) == (command["row"], command["value"]), "wrong_field_value")
    if source == "edit":
        _check(tuple(scope[2:4]) == (command["role"], command["label"]), "wrong_edit")
        if len(scope) == 7:
            _check(scope[6] == command["target"], "changed_edit_target")
    if source in ("association", "symbol"):
        item = command["evidence_record"]
        if source == "association":
            _check(isinstance(item, dict) and isinstance(scope, (list, tuple)), "wrong_association")
        if source == "association" and (
            require_association_scope
            or len(scope) not in (3, 5)
            or any(k in item for k in ("epoch", "speech_revision", "complete"))
        ):
            _validate_association(scope, command, item)
            return
        _check(tuple(scope[:3]) == (source, item.get("key"), item.get("value")), "wrong_association")
        if len(scope) == 5:
            _check(tuple(scope[3:]) == (item.get("observed_value"), item.get("criterion")), "wrong_evidence")


class Transport:
    """One instance per session. Only a successful follow can start a held input."""

    def __init__(self):
        self.serial = 0
        self.held = None
        self.recovery_ids = set()
        self.recovery_voices = set()

    def propose(self, controller, command):
        state = controller.latest
        proposal = controller.proposed or {}
        grant = proposal.get("grant")
        if self.held is not None:
            _check(grant is None and command["op"] in ("move", "release"), "overlapping_hold")
            _check(command.get("source") != "allocation", "wrong_hold")
            grant = self.held
        else:
            validate(grant, command)
            if command.get("source") == "cue" and command.get("cue_recovery") is True:
                voice = controller.speech.current
                _check(
                    controller.cue_recovery_enabled and controller.speech.ready and voice
                    and grant["scope"][2][0] == state["stream"]
                    and voice.id not in self.recovery_voices
                    and grant["decision_id"] not in self.recovery_ids,
                    "invalid_cue_recovery",
                )
                _recovery_current(grant["scope"], state["seq"], state["epoch"], controller.speech.revision,
                                  (voice.id, voice.text))
                self.recovery_ids.add(grant["decision_id"])
                self.recovery_voices.add(voice.id)
            if command.get("source") == "comparison" and command["op"] == "click":
                window = getattr(getattr(controller, "analogies", None), "click_window", None)
                _check(
                    window and window.current(grant["scope"], state, controller.speech)
                    and type(grant.get("speech_revision")) is int
                    and grant["speech_revision"] == controller.speech.revision,
                    "withdrawn_comparison",
                )
            if command.get("source") == "allocation":
                _check(controller.speech.ready, "slot_speech_pending")
                _slot_current(grant["scope"], state["epoch"], controller.speech.revision)
            if command.get("source") == "association":
                item = command["evidence_record"]
                observer = controller.associations
                facts = observer.memory
                stamp = (state["epoch"], facts.version, facts.revision)
                _check(
                    proposal.get("association") == item
                    and controller.speech.ready
                    and getattr(observer, "pending", None) is None
                    and getattr(observer, "suspended", None) is False
                    and getattr(observer, "offer", None) == item
                    and item["speech_revision"] == controller.speech.revision
                    and tuple(item[k] for k in _RELATION) == stamp
                    and facts.current.get(item["key"]) == item["value"]
                    and item["key"] not in facts.answered,
                    "withdrawn_association",
                )
        self.serial += 1
        return dict(
            proposal_id=self.serial,
            decision_id=grant["decision_id"],
            scope_sha256=_digest(grant["scope"]),
            command_sha256=_digest(command),
            epoch=state["epoch"],
            revision=controller.speech.revision,
            observed_ms=state["ms"],
            expires_ms=state["expires_ms"],
        )

    def receipt(self, controller, op, sent):
        if not sent or op == "release":
            self.held = None
        elif op == "follow":
            self.held = controller.proposed["grant"]


def _relation_snapshot(row, previous):
    """A late amendment may finish after a reset. Only learning can open a new set."""
    stamp = tuple(row.get(k) for k in _RELATION)
    seq = row.get("seq")
    _check(_indices((*stamp, seq), 4), "invalid_relation_version")
    if previous:
        _check(previous[0] <= stamp and previous[1] <= seq, "old_relation_snapshot")
    if row["event"] == "learn":
        _check(stamp[2] == 0 and (not previous or previous[0][:2] < stamp[:2]), "old_learning_snapshot")
    elif not previous or stamp[0] != previous[0][0]:
        return None
    elif row["event"] == "relation_gap":
        _check(stamp[1] > previous[0][1] and stamp[2] > previous[0][2], "unversioned_relation_gap")
    elif stamp[1] != previous[0][1]:
        return None
    return stamp, seq


def verify(events, *, require_release=False, require_association_scope=False, require_allocation_scope=False, require_comparison_scope=False):
    """Replay ID, decision, binding, deadline and receipt checks. Never infer success."""
    decisions, used, sent = {}, set(), Counter()
    serial, last_seq, held, pending = 0, -1, None, None
    active = False
    safety_releases = 0
    release_due = False
    relation = None
    suspended = False
    retired = None
    click_generation = None
    decision_facts = {}
    answered = set()
    gap_seen, recovery_final = False, None
    recovery_candidates = set()
    recovery_ids = set()
    recovery_voices = set()
    for row in events:
        event = row["event"]
        _check(not release_due or event == "safety_release", "missing_safety_release")
        if event == "start":
            active = True
            gap_seen, recovery_final = False, None
            recovery_candidates.clear()
            relation = None
            click_generation = None
            suspended = False
            retired = None
        if event == "speech":
            for packet in row.get("events", ()):
                # Even an identical transcript delivered again is a new observation.
                recovery_candidates.clear()
                kind = packet.get("kind")
                if kind in ("gap", "error"):
                    gap_seen = kind == "gap"
                recovery_final = (
                    (packet.get("utterance_id"), str(packet.get("text", "")).strip())
                    if kind == "final" else None
                )
        if event in ("relation_suspend", "relation_retire"):
            _check(pending is None, "relation_changed_before_dispatch")
            stamp = tuple(row.get(k) for k in _RELATION)
            seq = row.get("seq")
            _check(_indices((*stamp, seq), 4), "invalid_relation_version")
            _check(relation is not None and seq >= relation[1], "old_relation_snapshot")
            previous = relation[0]
            if event == "relation_suspend":
                _check(not suspended and stamp == previous, "invalid_relation_suspension")
                suspended = True
                relation = stamp, seq
            else:
                _check(
                    stamp[0] >= previous[0] and stamp[1] == previous[1] + 1 and stamp[2] == 0,
                    "invalid_relation_retirement",
                )
                retired, relation, suspended = (stamp, seq), None, False
        if event == "comparison_retire":
            _check(active and pending is None and _indices((row.get("seq"), row.get("generation")), 2),
                   "invalid_comparison_retirement")
            _check(row["generation"] == (click_generation or 0) + 1, "old_comparison_retirement")
            click_generation = row["generation"]
        if event in ("learn", "relation_update", "relation_gap") and (
            require_association_scope or retired or suspended or all(k in row for k in _RELATION)
        ):
            _check(pending is None, "relation_changed_before_dispatch")
            _check(not suspended, "suspended_association")
            relation = _relation_snapshot(row, relation)
            if retired:
                _check(
                    relation is not None and relation[1] >= retired[1]
                    and relation[0][0] >= retired[0][0] and relation[0][1] > retired[0][1],
                    "retired_association",
                )
            if event == "learn":
                answered.clear()
        if event in _EVENTS and "selection" in row:
            n = row["decision_id"]
            _check(type(n) is int and n == len(decisions) + 1, "decision_order")
            _check(event == row["decision_event"] and (active or event in _STANDING), "wrong_decision_event")
            if event == "slot_choice" and require_allocation_scope:
                _slot_scope(row.get("scope"))
            decisions[n] = row
            if event == "cue_choice" and row.get("cue_recovery") is True and gap_seen and recovery_final:
                recovery_candidates.add(n)
            if event == "association_choice" and relation and not suspended:
                # A late reply can be recorded for diagnosis, but cannot be
                # authorized from facts that arrived after its publication.
                decision_facts[n] = relation[0]
        if event == "proposed":
            serial += 1
            seq, n, cmd = row["seq"], row["decision_id"], row["command"]
            _check(active and pending is None and row["proposal_id"] == serial and seq > last_seq, "proposal_order")
            _check(n in decisions and _digest(cmd) == row["command_sha256"], "unbound_command")
            grant = decisions[n]
            _check(row["scope_sha256"] == _digest(grant["scope"]), "wrong_decision_scope")
            _check(all(type(row[k]) is int and row[k] >= 0 for k in ("seq", "epoch", "revision")), "binding_version")
            _check(math.isfinite(row["observed_ms"]) and row["observed_ms"] <= row["expires_ms"], "binding_time")
            if held:
                _check(n == held[0] and cmd["op"] in ("move", "release"), "wrong_hold")
                _check(cmd.get("source") != "allocation", "wrong_hold")
                if cmd["op"] == "move":
                    _check((row["epoch"], row["revision"]) == held[1:], "old_hold")
                mode = "release" if cmd["op"] == "release" else "continuation"
            else:
                validate(
                    grant, cmd, require_association_scope=require_association_scope or suspended or retired is not None,
                    require_allocation_scope=require_allocation_scope,
                )
                if cmd.get("source") == "cue" and cmd.get("cue_recovery") is True:
                    _check(n in recovery_candidates and n not in recovery_ids and grant["scope"][4] not in recovery_voices
                           and grant.get("speculative") is False, "invalid_cue_recovery")
                    _recovery_current(grant["scope"], seq, row["epoch"], row["revision"], recovery_final)
                    recovery_ids.add(n)
                    recovery_voices.add(grant["scope"][4])
                if cmd.get("source") == "comparison" and cmd["op"] == "click" and (
                    require_comparison_scope or click_generation is not None or "speech_revision" in grant
                ):
                    _check(
                        cmd.get("generation") == (click_generation or 0)
                        and type(grant.get("speech_revision")) is int
                        and grant["speech_revision"] == row["revision"]
                        and grant["scope"][0] == row["epoch"],
                        "withdrawn_comparison",
                    )
                if cmd.get("source") == "association" and len(grant["scope"]) == len(_ASSOCIATION):
                    item = cmd["evidence_record"]
                    _check(
                        relation is not None and not suspended
                        and decision_facts.get(n) == relation[0] == tuple(item[k] for k in _RELATION)
                        and relation[1] <= seq
                        and item["epoch"] == row["epoch"]
                        and item["speech_revision"] == row["revision"]
                        and item["key"] not in answered,
                        "withdrawn_association",
                    )
                if cmd.get("source") == "allocation":
                    _slot_current(grant["scope"], row["epoch"], row["revision"])
                mode = "standing" if grant["event"] in _STANDING else ("reused" if n in used else "first_use")
            pending, last_seq = row, seq
        if event in ("sent", "denied"):
            _check(pending is not None, "orphan_receipt")
            for key in ("proposal_id", "seq", "decision_id", "command_sha256"):
                _check(pending[key] == row[key], "wrong_receipt")
            op = pending["command"]["op"]
            _check(row["op"] == op, "wrong_receipt_op")
            if event == "sent":
                if pending["command"].get("cue_recovery") is True:
                    _check(row["decision_id"] in recovery_candidates, "withdrawn_cue_recovery")
                    recovery_candidates.clear()
                    gap_seen = False
                if op != "release":
                    _check(pending["observed_ms"] <= row["dispatch_ms"] <= pending["expires_ms"], "expired_action")
                if op == "follow":
                    held = (row["decision_id"], pending["epoch"], pending["revision"])
                if op == "release":
                    held = None
                if pending["command"].get("source") == "association" and len(grant["scope"]) == len(_ASSOCIATION):
                    answered.add(pending["command"]["evidence_record"]["key"])
                used.add(row["decision_id"])
                sent[mode] += 1
            else:
                _check(row["reason"], "missing_denial")
                release_due = bool(held) and require_release
                if not release_due:
                    held = None
            pending = None
        if event == "safety_release":
            _check(
                held
                and pending is None
                and held[0] == row["decision_id"]
                and row["reason"] == ("denied" if release_due else "end"),
                "invalid_safety_release",
            )
            safety_releases += 1
            held = None
            active = release_due
            release_due = False
    _check(pending is None, "missing_receipt")
    _check(held is None or not require_release, "missing_safety_release")
    return dict(
        sent=sent,
        decisions=len(decisions),
        used=len(used),
        safety_releases=safety_releases,
        missing_release=held is not None,
    )
