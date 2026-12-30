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


def validate(grant, command):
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
        version, _, role, member, cell, (x, y, r, b) = scope
        _check(choice == role == command["role"] and role in ("select", "assign", "confirm"), "wrong_slot_role")
        _check((version, member, cell) == (command["version"], command["member"], command["cell"]), "wrong_slot")
        _check([tuple(p) for p in command["points"]] == [((x + r) // 2, (y + b) // 2)], "wrong_slot_point")
    if source == "cue":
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
        _check(tuple(scope[:3]) == (source, item.get("key"), item.get("value")), "wrong_association")
        if len(scope) == 5:
            _check(tuple(scope[3:]) == (item.get("observed_value"), item.get("criterion")), "wrong_evidence")


class Transport:
    """One instance per session. Only a successful follow can start a held input."""

    def __init__(self):
        self.serial = 0
        self.held = None

    def propose(self, controller, command):
        state = controller.latest
        proposal = controller.proposed or {}
        grant = proposal.get("grant")
        if self.held is not None:
            _check(grant is None and command["op"] in ("move", "release"), "overlapping_hold")
            grant = self.held
        else:
            validate(grant, command)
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


def verify(events, *, require_release=False):
    """Replay ID, decision, binding, deadline and receipt checks. Never infer success."""
    decisions, used, sent = {}, set(), Counter()
    serial, last_seq, held, pending = 0, -1, None, None
    active = False
    safety_releases = 0
    release_due = False
    for row in events:
        event = row["event"]
        _check(not release_due or event == "safety_release", "missing_safety_release")
        if event == "start":
            active = True
        if event in _EVENTS and "selection" in row:
            n = row["decision_id"]
            _check(type(n) is int and n == len(decisions) + 1, "decision_order")
            _check(event == row["decision_event"] and (active or event in _STANDING), "wrong_decision_event")
            decisions[n] = row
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
                if cmd["op"] == "move":
                    _check((row["epoch"], row["revision"]) == held[1:], "old_hold")
                mode = "release" if cmd["op"] == "release" else "continuation"
            else:
                validate(grant, cmd)
                if cmd.get("source") == "allocation":
                    _check(grant["scope"][1] == row["epoch"], "wrong_slot_epoch")
                mode = "standing" if grant["event"] in _STANDING else ("reused" if n in used else "first_use")
            pending, last_seq = row, seq
        if event in ("sent", "denied"):
            _check(pending is not None, "orphan_receipt")
            for key in ("proposal_id", "seq", "decision_id", "command_sha256"):
                _check(pending[key] == row[key], "wrong_receipt")
            op = pending["command"]["op"]
            _check(row["op"] == op, "wrong_receipt_op")
            if event == "sent":
                if op != "release":
                    _check(pending["observed_ms"] <= row["dispatch_ms"] <= pending["expires_ms"], "expired_action")
                if op == "follow":
                    held = (row["decision_id"], pending["epoch"], pending["revision"])
                if op == "release":
                    held = None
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
