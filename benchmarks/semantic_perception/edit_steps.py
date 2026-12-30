"""Read a repeated edit/confirm protocol from instructions, then verify state changes.

The caption in a request is not itself an executable control. Completion needs
both a current request and a separate observed control with a selected state.
"""

from __future__ import annotations

import re
from freefall.perception.controls import analyze_controls
from freefall.perception.workarea import analyze_workarea

if __package__:
    from . import edit_intent, edit_return, placement, stepper
    from .drag_result import DragProof
    from .graphic_study import GraphicStudy
    from .edit_handoff import Handoff
    from .edit_successor import Successor
    from .text_drag import TextDragProof
    from .text_recheck import TextRecheck
else:
    import edit_intent
    import edit_return
    import placement
    import stepper
    from drag_result import DragProof
    from graphic_study import GraphicStudy
    from edit_handoff import Handoff
    from edit_successor import Successor
    from text_drag import TextDragProof
    from text_recheck import TextRecheck

_VERB = re.compile(r"\b(?:click|tap|select|press|choose)\s+([^\n.!?;,]{1,48}?)\s+after\s+(?:each|every)\s+\w+", re.I)
_NEG = re.compile(r"\b(?:don't|don’t|not|never|avoid|without|unless|instead of|except|pause|cancel)\b", re.I)
_END = re.compile(r"\b(?:click|tap|select|press|choose)\s+([^\n.!?;,]{1,40}?)\s+at\s+the\s+end\b", re.I)
_CONDITIONAL_END = re.compile(r"\b(?:if|until|before|only|after|when|while|once|provided|depending)\b", re.I)


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def stated(text, label):
    return bool(words(label)) and " " + words(label) + " " in " " + words(text) + " "


def extract(text):
    clauses = re.split(r"[.!?\n;]", text)
    commits = [m[1].strip() for line in clauses for m in _VERB.finditer(line) if not _NEG.search(line)]
    ends = [(line, m) for line in clauses for m in _END.finditer(line)]
    if len(commits) != 1 or sum(not _NEG.search(line) for line, _ in ends) > 1 or len(commits[0].split()) > 5:
        return None
    finish = ""
    if len(ends) == 1:
        line, match = ends[0]
        blocked = any(_NEG.search(other) and stated(other, match[1]) for other in clauses)
        if not (blocked or _CONDITIONAL_END.search(line) or line[match.end() :].strip()) and words(match[1]) != words(
            commits[0]
        ):
            finish = match[1].strip()
    plan = dict(confirm=commits[0], finish=finish)
    if toggle := edit_return.permission(clauses):
        plan["toggle"] = toggle
    adjust = stepper.extract(text)
    if adjust:
        plan["stepper"] = adjust
    return plan


def _unique(controls, label):
    matches = [c for c in controls if words(c["text"]) == words(label)]
    if len(matches) != 1 or matches[0]["id"] is None or matches[0]["score"] < 0.65:
        return None
    return matches[0]


def _projected_duplicate(obj, groups, tracked, state):
    """A set of OCR lines may also be projected on its moving parent surface."""
    from freefall.perception.controls import _area, _intersection, _iou

    rows = obj.get("text_rows") or ()
    evidence = obj.get("evidence") or {}
    stamp = evidence.get("moving_text")
    text = obj.get("text")
    if (
        not text
        or not 1 <= len(rows) <= 8
        or not all(isinstance(row.get("text"), str) and placement._box(row.get("box")) for row in rows)
        or " ".join(row["text"] for row in rows) != text
        or not stamp
        or stamp != evidence.get("text")
        or not placement._box(obj.get("box"))
    ):
        return False
    matched = set()
    for row in rows:
        box = row["box"]
        if _intersection(box, obj["box"]) < 0.9 * _area(box):
            return False
        key = _reading_key(row["text"])
        handback = key.endswith(" —") and edit_intent.ownership(key[:-1]) == "return"
        peers = groups.get(key, ())
        if handback:
            # Another direct track at this site is a conflict, never a replacement
            # for an independently observed line. Preserve other paragraph rules.
            peers = (*peers, *tracked.get(key, ()))
        matches = [
            peer
            for _, ms, peer in peers
            if peer["evidence"]["text"] == stamp
            and (handback or peer["text"] == row["text"])
            and state["ms"] - ms <= placement._PANEL_TTL_MS
            and _iou(box, peer["box"]) >= 0.86
        ]
        if len(matches) != 1 or matches[0]["id"] in matched:
            return False
        peer = matches[0]
        # A common index only finds candidates. Require the literal line as
        # well as its exact rectangle, after checking for conflicting variants.
        if handback and (
            obj.get("status") != "tracked" or set(evidence) != {"text", "moving_text"}
            or peer["id"] == obj.get("id") or peer["status"] != "observed"
            or peer.get("text_rows") or peer.get("text_projection")
            or peer["text"] != row["text"] or tuple(peer["box"]) != tuple(box)
            # Two parents must not silently claim the same direct row.
            or any(
                other is not obj and (other.get("evidence") or {}).get("moving_text") == stamp
                and any(tuple(line.get("box") or ()) == tuple(box) for line in other.get("text_rows") or ())
                for other in state["objects"]
            )
        ):
            return False
        matched.add(peer["id"])
    return True


def _reading_key(text):
    # Only a complete return clause followed by a line-ending dash can
    # supersede an older OCR dash variant at the same site.
    key = text.strip().casefold()
    if key.endswith(("-", "–", "—")) and edit_intent.ownership(key[:-1]) == "return":
        return key[:-1].rstrip() + " —"
    return key


def edit_view(state):
    """Retire superseded OCR-only rectangles, leaving the source and all tracks intact."""
    groups, tracked = {}, {}
    for obj in state["objects"]:
        proof = obj.get("evidence") or {}
        if (
            obj.get("status") not in ("observed", "tracked")
            or not obj.get("text")
            or not placement._box(obj.get("box"))
            or set(proof) != {"text"}
            or not isinstance(proof["text"], dict)
        ):
            continue
        sample = proof["text"]
        seq, ms = sample.get("seq"), sample.get("ms")
        if type(seq) is not int or type(ms) not in (float, int):
            continue
        if not obj.get("since", 0) <= seq <= state["seq"] or not 0 <= ms <= state["ms"]:
            continue
        target = tracked if obj["status"] == "tracked" else groups
        target.setdefault(_reading_key(obj["text"]), []).append((seq, ms, obj))
    superseded = set()
    for name, readings in groups.items():
        # An independent track with a newer direct reading can supersede
        # stale OCR-only text. It can never delete another tracked object.
        later_readings = [*readings, *tracked.get(name, ())]
        for seq, ms, obj in readings:
            a = obj["box"]
            for later, stamp, new in later_readings:
                if later <= seq or not ms < stamp or state["ms"] - stamp > placement._PANEL_TTL_MS:
                    continue
                b = new["box"]
                if all(
                    min(a[i + 2], b[i + 2]) - max(a[i], b[i]) >= 0.82 * max(a[i + 2] - a[i], b[i + 2] - b[i])
                    for i in (0, 1)
                ):
                    superseded.add(obj["id"])
                    break
    objects = []
    for obj in state["objects"]:
        if obj.get("id") in superseded:
            continue
        if _projected_duplicate(obj, groups, tracked, state):
            # Preserve the tracked container and its measured lines. Use
            # the tighter direct crop only once for paragraph layout.
            obj = dict(obj, text="", evidence={k: v for k, v in obj["evidence"].items() if k != "text"})
        objects.append(obj)
    return dict(state, objects=objects)


def _request(layout, utterance):
    return edit_intent.request(layout, utterance)


def propose(layout, plan, sentence):
    """Turn an unambiguous, active instruction into one edit or its confirmation."""
    controls = layout["controls"]
    if any(edit_intent.ownership(p["text"]) == "pause" for p in layout["paragraphs"]):
        return None
    confirmation = _unique(controls, plan["confirm"])
    if not confirmation or not sentence or not sentence.final:
        return None
    request = _request(layout, sentence.text)
    if not request:
        return None
    named = [
        o
        for o in controls
        if o["group"] is not None and o["text"] and stated(request, o["text"]) and stated(sentence.text, o["text"])
    ]
    if len(named) != 1:
        return None
    choice = _unique(controls, named[0]["text"])
    if not choice or choice["id"] == confirmation["id"] or choice["selected"] is None:
        return None
    group = [o for o in controls if o["group"] == choice["group"]]
    if sum(o["selected"] is True for o in group) != 1:
        return None
    if choice["selected"]:
        action, target = "confirm", confirmation
        reason = f"The requested option {choice['text']} is visibly selected. Confirm the completed change."
    else:
        action, target = "choose", choice
        reason = f"The requested option {choice['text']} is visible in a control group and is not selected."
    return dict(
        uid=sentence.id,
        request=request,
        option=choice["text"],
        action=action,
        reason=reason,
        label=target["text"],
        box=target["box"],
        target=target["id"],
        binding=dict(kind="selection", id=choice["id"], box=tuple(choice["box"])),
    )


def placement_proposal(layout, plan, sentence, image, state):
    if not sentence or not sentence.final:
        return None
    request = _request(layout, sentence.text)
    commit = _unique(layout["controls"], plan["confirm"])
    if not request or not commit or any(edit_intent.ownership(p["text"]) == "pause" for p in layout["paragraphs"]):
        return None
    area = analyze_workarea(image, state)
    observed = placement.place(plan["placement"], request, area, layout=layout, state=state)
    if not observed:
        return None
    item = dict(uid=sentence.id, request=request, option=observed["option"], reason=observed["reason"])
    pt = observed["points"][0]
    elements = [
        o
        for o in area["elements"]
        if o["draggable"] and o["box"][0] <= pt[0] < o["box"][2] and o["box"][1] <= pt[1] < o["box"][3]
    ]
    if len(elements) != 1 or elements[0].get("id") in (None, commit["id"]):
        return None
    item["binding"] = dict(
        kind="placement",
        id=elements[0]["id"],
        box=tuple(area["box"]),
        region=tuple(elements[0]["box"]),
        inspector=observed.get("inspector"),
    )
    element = elements[0]
    if element.get("text_like"):
        if not element.get("text") or element.get("text_ids") != [element["id"]]:
            return None
        item["binding"]["caption"] = element["text"]
    if observed["satisfied"]:
        return dict(item, action="confirm", label=commit["text"], target=commit["id"], box=commit["box"])
    return dict(
        item,
        action="place",
        label=observed["option"],
        target=elements[0]["id"],
        box=elements[0]["box"],
        points=observed["points"],
    )


def level_proposal(plan, request, state, layout, sentence, previous):
    if previous:
        if previous["action"] != "adjust" or previous["uid"] != sentence.id or previous["request"] != request:
            return None
        reading = stepper.readback(previous["stepper"], state, layout)
    else:
        reading = stepper.propose(plan["stepper"], request, state, layout)
    commit = _unique(layout["controls"], plan["confirm"])
    if not reading or not commit or commit["id"] == reading["id"]:
        return None
    done = reading["satisfied"]
    target = commit if done else reading
    return dict(
        uid=sentence.id,
        request=request,
        reason=reading["reason"],
        option=f"{reading['owner']} {reading['attribute']} to {reading['goal']}",
        action="confirm" if done else "adjust",
        label=commit["text"] if done else reading["label"],
        target=target["id"],
        box=target["box"],
        stepper=reading,
        binding=dict(kind="level", site=reading["site"], goal=reading["goal"], current=reading["current"]),
    )


def _sent_key(proposal):
    key = proposal["uid"], proposal["action"]
    return (*key, proposal["stepper"]["current"]) if proposal["action"] == "adjust" else key


def decision_input(proposal):
    check = proposal.get("language_check")
    menu = {
        "click": "Click "
        + proposal["label"]
        + " to "
        + ("confirm the requested change" if proposal["action"] == "confirm" else "select the requested option"),
        "wait": "Wait if the intended option is unclear or another participant has control",
    }
    if proposal["action"] == "place":
        menu.pop("click")
        menu["drag"] = "Drag the unique visible object as requested. " + proposal["option"]
    if proposal["action"] == "finish":
        menu["click"] = "Click " + proposal["label"] + " to finish the completed work"
    if proposal["action"] == "adjust":
        menu["click"] = "Use " + proposal["label"] + " once to move toward the requested value and recheck the reading"
    evidence = "Request: " + proposal["request"] + "\n" + proposal["reason"] + "\nCurrent control: " + proposal["label"]
    if check:
        evidence += "\nIndependent spoken reading: " + check["transcript"]
    return evidence, menu


def decide(decider, proposal, panel=None):
    check = proposal.get("language_check")
    if check and not (panel.supports(proposal) if panel else edit_return.supported(check)):
        return dict(review=True, reason="unresolved_speech")
    evidence, menu = decision_input(proposal)
    answer = decider.choose(evidence, menu)
    return dict(
        menu=menu,
        selection=answer.choice,
        review=answer.needs_review,
        confidence=answer.confidence,
        route=answer.route,
        sonic_ms=round(answer.latency_ms, 2),
    )


class Edits:
    def __init__(self, plan, log):
        self.plan = plan
        self.log = log
        self.previous = None
        self.last_seq = None
        self.sent = set()
        self.done = set()
        self.paused = False
        self.checked_voice = None
        self.finished = set()
        self.source = None
        self.handbacks = set()
        self.handoff = None
        self.returned = None
        self.pending = None
        self.confirmed = False
        self.successor = self.commit_preview = None
        self.revision = 0
        self.wait_reason = None
        self.drag_proof = self.preview = None
        self.early_confirmation = None
        self.forecast = None
        self.forecast_enabled = False
        self.readings = None
        self.prior_readings = None
        self.blank = None

    def submit_text(self, sample, rows, accepted):
        self.prior_readings = self.readings
        self.readings = None
        if rows and len(rows) == accepted and all(r.get("text") and placement._box(r.get("box")) for r in rows):
            self.readings = sample.stream, sample.epoch, sample.seq, sample.ms, rows

    def _wait(self, state, reason):
        if self.previous is not None:
            self.revision += 1
        self.previous = self.last_seq = None
        if self.wait_reason != reason:
            self.log(event="edit_wait", seq=state["seq"], reason=reason)
            self.wait_reason = reason

    def _invalidate(self):
        self.returned = None
        self.pending = None
        self.drag_proof = self.preview = None
        self.confirmed = False
        self.successor = self.commit_preview = None
        self.previous = self.last_seq = None
        self.revision += 1

    def _control(self, messages, sentence, speech, image, state):
        # Do not splice unrelated captions into a synthetic handback. A return
        # already on screen at takeover cannot release a later pause.
        visible = {words(s) for s in messages if edit_intent.ownership(s) == "return"}
        released = bool(visible - self.handbacks)
        command = None
        if sentence and sentence.final and speech.ready:
            voice = sentence.id, sentence.text
            if voice != self.checked_voice:
                self.checked_voice = voice
                command = edit_intent.ownership(sentence.text)
                if self.pending and self.pending["uid"] != sentence.id:
                    self.pending = None
                if not edit_intent.completed(sentence.text):
                    self.confirmed = False
        if command == "pause" or any(edit_intent.ownership(s) == "pause" for s in messages):
            self.handbacks = visible
            if command == "pause" or not self.paused or not self.handoff or self.handoff.prev:
                self.handoff = Handoff(state, speech, log=self.log)
            if not self.paused:
                self._invalidate()
            self.paused = True
        elif self.paused and (
            (speech.ready and (command == "return" or released))
            or (
                self.handoff
                and self.handoff.ready(
                    state, speech, sentence, self.readings,
                    lambda: analyze_controls(image, edit_view(state)["objects"]),
                )
            )
        ):
            self.handbacks = visible
            self.paused = False
            self._invalidate()
            if self.plan.get("toggle") and not released and command != "return":
                self.returned = edit_return.ReturnedPanel.open(self.handoff, state, speech, sentence)
            self.handoff = None
            if sentence:
                self.done.add(sentence.id)
            return True
        elif speech.ready:
            self.handbacks = visible
        if self.paused and sentence:
            self.done.add(sentence.id)
        return False

    def _readback(self, proposal, image=None, state=None):
        sent = self.pending
        if not sent:
            return True
        if sent["action"] == "adjust":
            # Only level_proposal can produce a validated subsequent reading.
            return (
                proposal.get("stepper") is not None
                and all(proposal[k] == sent[k] for k in ("uid", "request", "option"))
                and proposal["stepper"]["current"] == sent["stepper"]["next_value"]
                and proposal["stepper"]["goal"] == sent["stepper"]["goal"]
            )
        if proposal["action"] != "confirm" or any(proposal[k] != sent[k] for k in ("uid", "request", "option")):
            return False
        old, new = sent["binding"], proposal["binding"]
        if old["kind"] != new["kind"]:
            return False
        if old["kind"] == "toggle":
            return proposal.get("icon") is not None and sent.get("icon") is not None
        if old["kind"] == "placement":
            if old.get("caption") or new.get("caption"):
                return bool(
                    self.drag_proof
                    and old.get("caption") == new.get("caption")
                    and self.drag_proof.reacquired(image, state, new)
                )
            if old["id"] == new["id"]:
                return old["box"] == new["box"] and old.get("inspector") == new.get("inspector")
            study = getattr(self.drag_proof, "study", None)
            extra = bool(self.blank and study and study.readback(image, state, new))
            return bool(self.drag_proof and self.drag_proof.reacquired(image, state, new)) or extra
        # Selecting an option can redraw the control and change its OCR ID.
        # Keep the unique caption and require the same physical site as well.
        a, b = old["box"], new["box"]
        return all(
            min(a[i + 2], b[i + 2]) - max(a[i], b[i]) >= 0.7 * max(a[i + 2] - a[i], b[i + 2] - b[i]) for i in (0, 1)
        )

    def _recheck_text(self, image, state, speech, layout, item, prior):
        proof = self.drag_proof
        watch = getattr(proof, "recheck", None)
        if not watch or not watch.active or not proof.first:
            return False
        if (
            not self.pending
            or not item
            or item.get("action") != "confirm"
            or any(
                edit_intent.ownership(p["text"])
                or edit_intent._REPAIR.search(p["text"])
                or edit_intent._NEGATIVE.search(p["text"])
                for p in layout["paragraphs"]
            )
        ):
            return watch.stop()
        packets = [self.readings]
        if edit_intent.same_readings(prior, self.readings) and self.readings[2] < state["seq"]:
            packets.append(prior)
        packet = next((p for p in packets if p and self._packet_confirms(item, layout, state, watch.voice, p)), None)
        return watch.check(image, state, speech, proof, self.pending, item, packet)

    def _observe_sent_text(self, image, state, speech, prior=None):
        """Collect readback only while the next utterance is still being heard."""
        if (
            not self.pending
            or not self.drag_proof
            or self.pending["action"] != "place"
            or not self.pending["binding"].get("caption")
        ):
            return
        last = next((u for u in reversed(speech.sentences) if u.final), None)
        if not last or last.id != self.pending["uid"]:
            return
        view = edit_view(state)
        layout = analyze_controls(image, view["objects"])
        if not _request(layout, last.text):
            layout = edit_intent.regroup(layout, view, self.readings, last.text)
        result = placement_proposal(layout, self.plan, last, image, view)
        if result and result["action"] == "confirm":
            self._readback(result, image, view)
        self._recheck_text(image, view, speech, layout, result, prior)

    def _observe_sent_graphic(self, image, state, speech, prior, study, layout):
        """Never create a proposal for the controller before the speech endpoint."""
        if not self.pending or self.pending is not study.sent or not study.listening(speech, state):
            return
        sentence = study.sentence
        view = state
        if self.readings[2] <= study.proof.stamp[2]:
            return
        current = placement_proposal(layout, self.plan, sentence, image, view)
        if not current:
            study.observe(image, view, None, None)
            return
        packets = [self.readings]
        if edit_intent.same_readings(prior, self.readings) and self.readings[2] < state["seq"] and self.readings[3] <= state["ms"]:
            packets.append(prior)
        packet = next((p for p in packets if p and self._packet_confirms(current, layout, view, sentence, p)), None)
        study.observe(image, view, current, packet[2:4] if packet else None)

    def _after_blank(self, proposal, layout, state, sentence, packet):
        """A silent endpoint can only verify an already sent edit, never initiate one."""
        if proposal["action"] != "confirm" or not packet or not self.pending:
            return False
        _, first, after = self.blank
        _, _, seq, ms, _ = packet
        if not (first < seq and after < ms):
            return False
        return self._packet_confirms(proposal, layout, state, sentence, packet)

    def _packet_confirms(self, proposal, layout, state, sentence, packet):
        _, _, seq, ms, _ = packet
        verified = edit_intent.regroup(layout, state, packet, sentence.text, readback=True)
        if verified is layout or _request(verified, sentence.text) != proposal["request"]:
            return False
        # Verify the control captions and the instruction in one complete sample.
        # Selection, position and numeric changes also have to pass _readback.
        binding = proposal["binding"]
        controls = [_unique(layout["controls"], self.plan["confirm"])]
        if binding["kind"] == "selection":
            controls.append(_unique(layout["controls"], proposal["option"]))
        if any(not c or not c.get("text_ids") for c in controls):
            return False
        ids = {i for c in controls for i in c["text_ids"]}
        objects = {o["id"]: o for o in state["objects"] if "id" in o}
        if binding["kind"] == "level" or binding.get("inspector"):
            meters = [o for o in objects.values() if placement._RATIO.search((o.get("text") or "").strip())]
            if len(meters) != 1:
                return False
            ids.add(meters[0]["id"])
        if binding["kind"] == "placement" and objects.get(binding["id"], {}).get("text"):
            ids.add(binding["id"])
        return all(
            i in objects
            and objects[i].get("status") in ("tracked", "observed")
            and objects[i].get("text")
            and objects[i].get("evidence", {}).get("text") == {"seq": seq, "ms": ms}
            for i in ids
        )

    def _successor(self, state, layout, messages, speech, prior):
        watch = self.successor
        if not watch:
            return None
        if watch.invalid(state, speech, messages):
            self.successor = None
            self.confirmed = False
            return None
        status = watch.observe(state, layout, self.plan, self.readings, prior, _unique)
        if not status:
            self.confirmed = False
            return None
        if not self.confirmed:
            self.log(event="edit_successor", kind=status[0], seq=state["seq"], source=watch.seq)
        self.confirmed = True
        if status[0] == "changed":
            self.successor = None
        elif speech.ready and watch.uid not in self.finished:
            return watch.finish(status, speech, self.plan)
        return None

    def observe(self, image, state, speech):
        self.forecast = None
        self.early_confirmation = None
        self.commit_preview = None
        prior, self.prior_readings = self.prior_readings, None
        messages = [o["text"] for o in state["objects"] if o.get("text")]
        sentence = speech.sentences[-1] if speech.sentences else None
        endpoint = getattr(speech, "latest_final", None)
        blank = endpoint is not None and not endpoint.text
        if blank and (not self.blank or endpoint.id != self.blank[0]):
            self.blank = endpoint.id, state["seq"], max(endpoint.end_ms, state["ms"])
        elif not blank:
            self.blank = None
        source = state.get("stream"), state.get("epoch")
        discontinuity = self.source is not None and (self.source != source or state.get("reset"))
        self.source = source
        if discontinuity:
            self._invalidate()
            if sentence:
                self.done.add(sentence.id)
        if self._control(messages, None if blank else sentence, speech, image, state):
            return self._wait(state, "reacquire_after_handback")
        if self.paused:
            return self._wait(state, "other_participant")
        if state["phase"] == "baseline" or state.get("reset") or discontinuity:
            return self._wait(state, "discontinuity")
        # A partial may have been replaced by a blank in this very batch.
        # Check revision continuity before using either text-drag proof.
        guard = getattr(self.drag_proof, "recheck", None)
        if self.pending and guard and not guard.voice_allows(speech, state):
            return self._wait(state, "unresolved_speech")
        terminal = layout = None
        if self.successor:
            state = edit_view(state)
            layout = analyze_controls(image, state["objects"])
            terminal = self._successor(state, layout, messages, speech, prior)
        study = getattr(self.drag_proof, "study", None)
        if study and study.active:
            state = edit_view(state)
            layout = analyze_controls(image, state["objects"])
            button = _unique(layout["controls"], self.plan["confirm"])
            if (self.pending is not study.sent
                    or _request(layout, study.sentence.text) != study.sent["request"]
                    or any(edit_intent.ownership(p["text"]) or edit_intent._REPAIR.search(p["text"])
                           or edit_intent._NEGATIVE.search(p["text"]) for p in layout["paragraphs"])
                    or not study.panel_unchanged(self.readings, button, state)):
                study.stop()
        if not speech.ready:
            if study and study.active:
                self._observe_sent_graphic(image, state, speech, prior, study, layout)
            self._observe_sent_text(image, state, speech, prior)
            return self._wait(state, "await_final")
        if study and study.active:
            study.endpoint(speech, state)
        if not sentence or not sentence.final:
            return self._wait(state, "await_final")
        if not terminal and blank and (not self.pending or self.pending["uid"] != sentence.id):
            return self._wait(state, "await_next_request")
        if not 0 <= state["ms"] - sentence.end_ms <= 25000:
            return self._wait(state, "expired_request")
        proposal = terminal
        if self.returned and self.returned.sentence != sentence:
            self.returned = None
        if not terminal and self.returned:
            if self.returned.blocked:
                return self._wait(state, "await_new_panel_evidence")
            state = edit_view(state)
            layout = analyze_controls(image, state["objects"])
            commit = _unique(layout["controls"], self.plan["confirm"])
            proposal = self.returned.observe(
                image, state, speech, layout, self.readings, commit, self.pending
            )
            used = self.readings
            if not proposal and edit_intent.same_readings(prior, self.readings):
                # A delivered packet is published on the next visual tick.
                # Use the old evidence only if the new readings are identical.
                proposal = self.returned.observe(image, state, speech, layout, prior, commit, self.pending)
                used = prior
            if not proposal:
                return self._wait(state, "await_new_panel_evidence")
            if blank and (proposal["action"] != "confirm" or used[2] <= self.blank[1] or used[3] <= self.blank[2]):
                return self._wait(state, "await_fresh_readback")
        elif not terminal:
            if sentence.id in self.done:
                return self._wait(state, "await_next_request")
            if layout is None:
                state = edit_view(state)
                layout = analyze_controls(image, state["objects"])
            request = _request(layout, sentence.text)
            if not request:
                layout = edit_intent.regroup(layout, state, self.readings, sentence.text)
                request = _request(layout, sentence.text)
            if not request:
                if self.wait_reason != "request_mismatch":
                    self.log(
                        event="request_evidence",
                        seq=state["seq"],
                        uid=sentence.id,
                        paragraphs=[(p["text"], p.get("box")) for p in layout["paragraphs"]],
                        readings=[
                            (o["text"], o.get("box"), o.get("evidence", {}).get("text"))
                            for o in state["objects"]
                            if o.get("text")
                        ],
                    )
                return self._wait(state, "request_mismatch")
            if not _unique(layout["controls"], self.plan["confirm"]):
                return self._wait(state, "confirmation_unbound")
            if self.plan.get("stepper"):
                proposal = level_proposal(self.plan, request, state, layout, sentence, self.pending)
                if self.pending and self.pending["action"] == "adjust" and not proposal:
                    return self._wait(state, "await_level_readback")
            if not proposal:
                proposal = propose(layout, self.plan, sentence)
            if not proposal and self.plan.get("placement"):
                proposal = placement_proposal(layout, self.plan, sentence, image, state)
        if not proposal:
            return self._wait(state, "unresolved_target_or_state")
        verified = self._readback(proposal, image, state)
        if blank and self.pending and self.pending.get("binding", {}).get("caption"):
            verified = self._recheck_text(image, state, speech, layout, proposal, prior) or verified
        if not verified:
            return self._wait(state, "await_readback")
        if (
            not terminal and not self.returned and blank
            and not self._after_blank(proposal, layout, state, sentence, self.readings)
        ):
            # annotate() runs after feed(). Its packet first appears in the
            # next state. Never bridge a partial or conflicting new reading.
            if not (
                edit_intent.same_readings(prior, self.readings)
                and self.readings[2] < state["seq"]
                and self.readings[3] <= state["ms"]
                and self._after_blank(proposal, layout, state, sentence, prior)
            ):
                self._wait(state, "await_fresh_readback")
                # The translation has two fresh reads. The control and
                # instruction must still be verified together before dispatch.
                if proposal["binding"].get("caption") and self.drag_proof and self.drag_proof.confirmed:
                    self.early_confirmation = dict(proposal, revision=self.revision + 1)
                return None
        if _sent_key(proposal) in self.sent:
            return self._wait(state, "already_dispatched")
        key = tuple(proposal[k] for k in ("uid", "request", "option", "action", "label", "target")) + (
            tuple(proposal["box"]),
            tuple(map(tuple, proposal.get("points", []))),
            proposal.get("binding"),
        )
        stable = key and key == self.previous and self.last_seq == state["seq"] - 1
        if not stable:
            self.revision += 1
            if self.forecast_enabled and not blank and not proposal.get("language_check") and proposal.get("reason"):
                # A preliminary description, never a control or a site.
                self.forecast = {
                    k: proposal[k] for k in ("uid", "request", "option", "action", "label", "reason")
                }
                self.forecast["revision"] = self.revision
            self.log(
                event="edit_evidence",
                seq=state["seq"],
                proposal={k: v for k, v in proposal.items() if k != "icon"},
                controls=[(o["id"], o["text"], o["selected"]) for o in layout["controls"]],
                text=[o["text"] for o in layout["paragraphs"]],
            )
        self.previous = key
        self.last_seq = state["seq"]
        self.wait_reason = None
        self.preview = None
        if stable and proposal["action"] == "confirm":
            self.commit_preview = Successor.begin(state, layout, proposal, speech, sentence, self.plan.get("finish"))
        if stable and image is not None and proposal["action"] == "place":
            site = proposal["binding"]
            if site.get("caption"):
                self.preview = TextDragProof(image, state, site, proposal["points"][-1])
                self.preview.recheck = TextRecheck(
                    self.preview, speech, proposal, _unique(layout["controls"], self.plan["confirm"])
                )
            elif site.get("inspector"):
                self.preview = DragProof(image, state, site, proposal["points"][-1])
                self.preview.study = GraphicStudy(self.preview, speech, proposal)
                self.preview.study.bind(self.readings, _unique(layout["controls"], self.plan["confirm"]))
        return dict(proposal, revision=self.revision) if stable else None

    def receipt(self, proposal):
        self.sent.add(_sent_key(proposal))
        self.previous = self.last_seq = None
        self.successor = None
        self.confirmed = False
        if proposal["action"] in ("choose", "place", "adjust"):
            self.pending = proposal
            self.drag_proof = self.preview if proposal["action"] == "place" else None
            study = getattr(self.drag_proof,"study",None)
            if study:
                if all(study.sent.get(k) == proposal.get(k) for k in ("uid","request","action","binding","option","points")):
                    study.sent = proposal
                else:
                    study.stop()
        if proposal["action"] == "confirm":
            self.returned = None
            self.pending = None
            self.drag_proof = None
            preview = self.commit_preview
            if preview and preview.accepts(proposal):
                self.successor = preview
            self.commit_preview = None
            self.done.add(proposal["uid"])
        if proposal["action"] == "finish":
            self.finished.add(proposal["uid"])
