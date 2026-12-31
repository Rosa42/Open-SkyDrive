"""Local-only visual controller. Input is a prompt, visible pixels and auditory evidence.

No task identifier, evaluation data, file names, browser handles or score access.
All decisions are proposals for a dedicated, isolated benchmark actuator.
"""

from __future__ import annotations

from collections import deque
from concurrent.futures import ThreadPoolExecutor, wait
from time import perf_counter
import re

import cv2 as cv

from freefall.perception.semantic import SemanticStream
from freefall.perception.episodes import VisualHistory
from freefall.perception.regions_fast import discover
from freefall.perception.occlusion import Tracker
from freefall.perception.released_text import ReleasedText
from freefall.perception.surfaces import observe as measure_surfaces
from freefall.perception.table_grid import measure_grid
from freefall.perception.decision_memory import DecisionMemory


if __package__:
    from . import (
        referent,
        connectors,
        edit_steps,
        event_binding,
        association_actions,
        relation_memory,
        contact_action,
        analogy,
        audio_response,
        field_transfer,
        field_rescan,
        visual_alignment,
        slot_actions,
    )
    from .acoustic_stream import AcousticStream
    from .background_speech import continuing_visual
    from .caption_proof import CaptionProof
    from .cue_recovery import CueBoundary, Recovery
    from .holding_rows import HoldingRows
    from .continuous_target import locate, occluded_request, request_veto
    from .visual_proof import reject_reason
    from .visual_bindings import VisualCycle, cue_state
    from .selection import prioritize
    from .shortcut_labels import SplitLabelProof, match_label
    from .shortcut_guard import ShortcutGuard
    from .interaction import hold, independent_pointer, select_hold
else:
    import referent
    import connectors
    import edit_steps
    import event_binding
    import association_actions
    import relation_memory
    import contact_action
    import analogy
    import audio_response
    import field_transfer
    import field_rescan
    import visual_alignment
    import slot_actions
    from acoustic_stream import AcousticStream
    from background_speech import continuing_visual
    from caption_proof import CaptionProof
    from cue_recovery import CueBoundary, Recovery
    from holding_rows import HoldingRows
    from continuous_target import locate, occluded_request, request_veto
    from visual_proof import reject_reason
    from visual_bindings import VisualCycle, cue_state
    from selection import prioritize
    from shortcut_labels import SplitLabelProof, match_label
    from shortcut_guard import ShortcutGuard
    from interaction import hold, independent_pointer, select_hold


def now():
    return perf_counter() * 1000


def center(box):
    x, y, r, b = box
    return ((x + r) // 2, (y + b) // 2)


def key_name(value):
    if not isinstance(value, str):
        return None
    if re.fullmatch(r"[a-zA-Z0-9]", value):
        return value.lower()
    return next(
        (
            k
            for k in ("Space", "Enter", "ArrowLeft", "ArrowRight", "ArrowDown", "ArrowUp")
            if k.lower() == value.lower()
        ),
        None,
    )


def compact(state, speech, instructions=""):
    objects = []
    for item in prioritize(state["objects"], instructions, speech, limit=20):
        obj = {key: item[key] for key in ("id", "box", "velocity", "status", "text", "label")}
        obj["text"] = obj["text"][:80]
        objects.append(obj)
    return dict(
        width=state["width"],
        height=state["height"],
        objects=objects,
        phase=state["phase"],
        events=[dict(kind=e["kind"], id=e["id"]) for e in state["events"][-6:]],
        speech=[s[:120] for s in speech[-3:]],
    )


def bind(action, state, source, revision, previous_revision, clock):
    """Bind to present targets only. Never reuse a coordinate after a gap or occlusion."""
    if revision != previous_revision:
        return "speech_revised"
    if source["stream"] != state["stream"] or source["epoch"] != state["epoch"]:
        return "discontinuity"
    if state["phase"] == "baseline" or not state["ms"] <= clock <= state["expires_ms"]:
        return "stale_frame"
    if not 0 <= clock - source["ms"] <= 8000:
        return "plan_expired"
    if action["op"] == "press":
        return "unbound_key"
    old = {o["id"]: o for o in source["objects"]}
    visible = {o["id"]: o for o in state["objects"]}
    points = []
    for ref in [action.get("target"), *action.get("waypoints", []), action.get("destination")]:
        if ref is None:
            continue
        if ref not in old or ref not in visible:
            return "lost"
        target = visible[ref]
        if target["since"] > source["seq"] or target["status"] in ("ambiguous", "reappeared"):
            return "reacquired"
        if any(old[ref].get(k) and old[ref][k] != target[k] for k in ("text", "label")):
            return "changed"
        points.append(center(target["box"]))
    return points


class Reader:
    """Full-frame OCR detection with local reuse of recently read identical patches."""

    def __init__(self, engine):
        self.engine = engine
        self.cache = []
        self.badges = {}
        self.viewplan = None
        self.contact_labels = False
        self.limit = 48

    def read(self, image):
        boxes = self.engine.detect(image)[: self.limit]
        rows = []
        patches = []
        pending = []
        for box in boxes:
            x, y, r, b = box
            roi = image[y:b, x:r]
            thumb = cv.resize(roi, (48, 16), interpolation=cv.INTER_AREA)
            item = next(
                (
                    v
                    for prev, p, v in self.cache
                    if max(abs(a - b) for a, b in zip(box, prev)) <= 1 and cv.norm(thumb, p, cv.NORM_INF) < 18
                ),
                None,
            )
            if item is None:
                pending.append(roi)
            rows.append(item)
            patches.append(thumb)
        fresh = iter(self.engine.recognize(pending))
        self.cache = [(box, thumb, item or next(fresh)) for box, thumb, item in zip(boxes, patches, rows)]
        recognized = [
            dict(box=list(box), text=value, confidence=score)
            for box, _, (value, score) in self.cache
            if value and score >= 0.8
        ]
        if self.badges:
            return event_binding.reread(image, recognized, self.badges, self.engine)
        if self.viewplan:
            return visual_alignment.reread(image, recognized, self.viewplan, self.engine)
        if self.contact_labels:
            return contact_action.reread(image, recognized, self.engine)
        return recognized


def choose(planner, decider, instructions, obs, history):
    start = now()
    untrusted = planner.suggest(instructions, obs, history)
    menu, rejected = [], []
    for item in untrusted:
        reason = reject_reason(item, obs, instructions)
        if reason:
            rejected.append(dict(id=item["id"], reason=reason))
        else:
            menu.append(item)
    report = dict(menu=menu, rejected=rejected, planning_ms=round(now() - start, 2))
    if not menu or all(m["op"] == "observe" for m in menu):
        return dict(**report, skip="no_candidate")
    prompt = instructions[:740]
    if obs["speech"]:
        prompt += "\nLatest audible evidence: " + obs["speech"][-1][:110]
    evidence = [(t["text"] or t["label"])[:32] for t in obs["objects"] if t["text"] or t["label"]]
    prompt += "\nVisible: " + ", ".join(evidence)[:160]
    result = decider.choose(prompt, {m["id"]: m["description"] for m in menu})
    return dict(
        **report,
        route=result.route,
        probabilities=result.probabilities,
        confidence=result.confidence,
        review=result.needs_review,
        selection=result.choice,
        sonic_ms=round(result.latency_ms, 2),
        action=next(m for m in menu if m["id"] == result.choice),
    )


def normalized(text):
    return " ".join(re.findall(r"[\w]+", text.casefold()))


def spoken_match(entry, utterance):
    """Require a complete addressed phrase. Exclusions take precedence over similarity."""
    heard = " " + " ".join(t for t in normalized(utterance).split() if t != "please") + " "
    trigger = " ".join(t for t in normalized(entry["heard"]).split() if t != "please")
    if not trigger or " " + trigger + " " not in heard:
        return False
    for s in entry["exclusions"]:
        value = normalized(s)
        if s.startswith(("“", '"', "‘")):
            if (
                s.casefold() in utterance.casefold()
                or any(trigger in normalized(q) for q in re.findall('[“"]([^”"]+)[”"]', utterance))
                or not heard.strip().startswith(trigger)
            ):
                return False
        elif value and " " + value + " " in heard:
            return False
    return True


def cue_options(entries, state, speech, instructions="", *, preview=False, confirmed=None, proof=None):
    """Ground explicit shortcuts in independent text matches. No implicit key bindings."""
    candidates = []
    for entry in entries:
        key = key_name(entry["key"])
        visible = normalized(entry["visible"])
        phrase = normalized(entry["heard"])
        # Key legends advertise an action. They do not establish when to perform it.
        if not key or not (visible or phrase) or visible == normalized(key):
            continue
        if not phrase and re.search(
            r"\b(?:match|matches|after|until|unless|once on|at the|when the|when a|when an)\b",
            entry.get("meaning", ""),
            re.I,
        ):
            # An external event does not follow from seeing the control label.
            continue
        match = None
        if visible:
            match = match_label(state["objects"], visible, key, instructions, proof=proof if phrase else None)
        if visible and match is None:
            continue
        if phrase:
            if not speech.sentences or (not speech.ready and not preview and confirmed is None):
                continue
            last = speech.sentences[-1]
            if not preview and confirmed is None and speech.current is not last:
                continue
            if confirmed is not None and (confirmed is not last or not last.final):
                continue
            if preview and last.final:
                continue
            if not 0 <= state["ms"] - last.end_ms < 3000:
                continue
            if not spoken_match(entry, last.text):
                continue
        candidates.append((entry, match))
    return candidates


def select_cue(decider, options, utterance):
    menu = {str(i): "Press " + e["key"] + " to " + e["meaning"] for i, (e, _) in enumerate(options)}
    menu["wait"] = "Wait without pressing a key. No requested action is available."
    evidence = ["Visible control: " + o["text"] for _, o in options if o]
    if utterance:
        evidence.append("Spoken: " + utterance[:140])
    answer = decider.choose("\n".join(evidence), menu)
    return dict(
        menu=menu,
        selection=answer.choice,
        route=answer.route,
        confidence=answer.confidence,
        review=answer.needs_review,
        sonic_ms=round(answer.latency_ms, 2),
    )


def select_reference(decider, utterance, match):
    relation = (
        "at speech onset"
        if not match["offset"]
        else (
            str(abs(match["offset"]))
            + " transitions "
            + ("before" if match["offset"] < 0 else "after")
            + " speech onset"
        )
    )
    menu = {"pick": "Select the matching image " + relation, "wait": "Wait, no matching image has been found"}
    answer = decider.choose(
        "Requested: " + utterance[:128] + ". A unique visual match is visible " + relation + ".", menu
    )
    return dict(
        menu=menu,
        selection=answer.choice,
        confidence=answer.confidence,
        review=answer.needs_review,
        route=answer.route,
        sonic_ms=round(answer.latency_ms, 2),
    )


def _copy_input(form, item):
    return ("field", form.version, (item["row"], item["column"]), item["value"],
            *field_transfer.decision_input(form.plan, item))


def _recall_copy(memory, form, speech):
    """No old instruction, chosen action, or screen location enters a new decision."""
    current = speech.current
    if (
        not current or current.id not in form.handled or form.audio_generation != speech.discontinuities
        or form.pending or form.deferred or form.unresolved or form.overflow or form.revalidating
        or form.paused_panel or form.comparison or form.committed or form.sent - form.verified
    ):
        return
    for key, (op, voice, _) in form.targets.items():
        if op != "copy" or voice != current or key in form.written:
            continue
        fact = memory.recall("field", form.version, key)
        if fact is None or ("copy", *key, fact.value, voice.id) in form.verified:
            continue
        item = dict(kind="copy", row=key[0], column=key[1], value=fact.value, utterance=current.text[:220])
        if memory.reconsider(fact, current, *field_transfer.decision_input(form.plan, item)):
            break


def _slot_input(slots, item):
    return ("slot", slots.version, item["member"], tuple(item["cell"]),
            *slot_actions.decision_input(slots.plan, item))


def _edit_input(item):
    return ("edit", item["revision"], (item["uid"], item["action"]), item["label"],
            *edit_steps.decision_input(item))


class Controller:
    def __init__(self, instructions, planner, decider, speech, *, ocr=None, captioner=None, log=None, speculate=False):
        self.stream = SemanticStream("window", max_gap_ms=250, detector=discover)
        self.recover_observations = False
        self.speech = speech
        self.instructions = instructions
        self.planner = planner
        self.decider = decider
        self.log = log or (lambda **kw: None)
        self.readers = {}
        self.reader = None
        if ocr is not None:
            self.reader = Reader(ocr)
            self.readers["text"] = self.reader.read
        if captioner is not None:
            self.readers["label"] = captioner.observe
        self.workers = ThreadPoolExecutor(max_workers=len(self.readers) + 2)
        self.memory = DecisionMemory(decider.prepare, clock=now) if speculate else None
        self._authority = None
        self.jobs = {}
        self.deadlines = {}
        self.history = deque(maxlen=5)
        self.history.append(dict(op="start", status="already performed once by evaluator"))
        self.follow = None
        self.latest = None
        self.pending = None
        self.proposed = None
        self.repeats = set()
        self.stop = False
        self.bindings = []
        self.responses = {}
        self.issued = {}
        self._cue_boundary = self._cue_recovery = None
        self.cue_wait = None
        self.cycles = {}
        self.shortcut_guard = ShortcutGuard()
        self.label_proof = None
        self.visual_history = VisualHistory()
        self.resolved = {}
        self.answered = set()
        self.gesture = None
        self.holding_rows = HoldingRows()
        self.pointer = True
        self.tracking_choices = {}
        self.released = ReleasedText()
        self.reference = None
        self.reference_choices = {}
        self.paths = None
        self.path_choices = {}
        self.edits = None
        self.edit_choices = {}
        self.signal_actions = None
        self.event_choices = {}
        self.associations = None
        self.association_choices = {}
        self.contacts = None
        self.alignment = None
        self.sounds = None
        self.fields = None
        self.direct_form = None
        self.field_choices = {}
        self.readback_scans = 0
        self.analogies = None
        self.compare_sample = None
        self.late_comparison = ()
        self.recheck_comparison = False
        self.comparison_choices = {}
        self.slots = None
        self.slot_choices = {}
        self.slot_capture = None
        self.cancelled = False
        self.last_voice = None
        self.decision_count = 0
        self.standing = {}

    def _begin_frame(self, state):
        if self.memory is None:
            return
        scope = (state["stream"], state["epoch"], self.speech.discontinuities, self.speech.revision)
        if self._authority != scope or state.get("reset"):
            # Forget only grants on these three paths. Their independently
            # observed facts can survive speech, but never authorize a send.
            for lane, grants in (
                ("edit", self.edit_choices), ("slot", self.slot_choices), ("field", self.field_choices),
            ):
                grants.clear()
                old = self.jobs.pop(lane, None)
                if old:
                    old[0].cancel()
            self._authority = scope
        self.memory.advance(state, self.speech)

    def _record(self, event, reply, scope, **fields):
        """Attach the identity of the actual model response before caching it."""
        if "selection" in reply:
            self.decision_count += 1
            reply.update(decision_id=self.decision_count, scope=scope, decision_event=event)
        self.log(event=event, **fields, **reply)

    def _recall(self, image, state):
        sentence = self.speech.current
        if sentence is None:
            return False, None
        if sentence.onset_ms is None or not 0 <= state["ms"] - sentence.onset_ms < 20000:
            return False, None
        if sentence.id in self.answered:
            return False, None
        if "reference" in self.jobs:
            job, uid = self.jobs["reference"]
            if not job.done():
                return True, None
            self.jobs.pop("reference")
            offset = job.result()
            self.resolved[uid] = offset
            self.log(event="time_reference", uid=uid, offset=offset, evidence=self.reference_trace)
        if sentence.id not in self.resolved:
            from temporal_query import resolve

            self.reference_trace = {}
            self.jobs["reference"] = (
                self.workers.submit(resolve, self.instructions, sentence.text, trace=self.reference_trace),
                sentence.id,
            )
            return True, None
        offset = self.resolved[sentence.id]
        if offset is None:
            return False, None
        match = self.visual_history.retrieve(image, state, sentence.onset_ms, offset)
        if not match:
            return True, None
        if "match" not in self.jobs:
            future = self.workers.submit(select_reference, self.decider, sentence.text, match)
            self.jobs["match"] = future, sentence.id, state, match, self.speech.revision
            self.log(event="match", seq=state["seq"], uid=sentence.id, match=match)
            return True, None
        job, uid, old, previous, revision = self.jobs["match"]
        if not job.done():
            return True, None
        self.jobs.pop("match")
        result = job.result()
        self._record("match_decision", result, (uid, previous["target"], previous["sample_ms"]), uid=uid)
        if uid != sentence.id or previous["target"] != match["target"] or match["sample_ms"] != previous["sample_ms"]:
            return True, None
        if result["review"] or result["selection"] != "pick":
            self.answered.add(uid)
            return True, None
        action = dict(op="click", target=match["target"])
        points = bind(action, state, old, self.speech.revision, revision, now())
        if isinstance(points, str):
            self.log(event="rejected", reason=points)
            return True, None
        self.proposed = dict(utterance=uid, grant=result)
        return True, dict(**action, points=points, source="recall")

    def prepare(self):
        from bindings import extract

        start = now()
        try:
            self.bindings = extract(self.instructions)
        except (TimeoutError, ValueError) as err:
            self.log(event="extract_error", error=type(err).__name__)
        self.log(event="bindings", items=self.bindings, latency_ms=round(now() - start, 1))
        self.label_proof = SplitLabelProof.build(self.bindings, self.instructions)
        self.pointer = independent_pointer(self.instructions, self.bindings)
        try:
            self.gesture = hold(self.instructions)
        except (TimeoutError, ValueError) as err:
            self.log(event="gesture_error", error=type(err).__name__)
        self.log(event="interaction", hold=self.gesture, pointer=self.pointer)
        entry = field_transfer.extract(self.instructions)
        if entry and self.reader:
            self.reader.limit = 112
            self.fields = field_transfer.Transfer(self.instructions, entry, self.log)
            self.fields.forecast_enabled = self.memory is not None
            self.log(event="field_protocol", plan=entry)
        audio_rule = audio_response.extract(self.instructions, self.bindings)
        if audio_rule and key_name(audio_rule["key"]):
            choice = audio_response.decide(self.decider, audio_rule)
            self._record("sound_choice", choice, audio_rule, rule=audio_rule)
            self.standing["sound"] = choice
            self.sounds = audio_response.Responses(
                audio_rule, choice, AcousticStream(16000, isolated=True, complete=True), self.log
            )
        comparisons = analogy.extract(self.instructions)
        if comparisons:
            self.analogies = analogy.Analogies(comparisons, self.log)
            self.log(event="comparisons", plan=comparisons)
        if self.reader:
            try:
                slots = slot_actions.extract(self.instructions)
            except (ValueError, TimeoutError) as exc:
                self.log(event="slot_error", error=type(exc).__name__)
            else:
                if slots:
                    self.slots = slot_actions.Slots(slots, self.log)
                    self.log(event="slot_plan", plan=slots)
        contact = contact_action.requirement(self.instructions)
        aim = visual_alignment.extract(self.instructions)
        if aim:
            choice = visual_alignment.decide(self.decider, aim)
            self._record("alignment_choice", choice, aim, condition=aim)
            self.standing["alignment"] = choice
            self.alignment = visual_alignment.Alignment(aim, choice, self.log)
            if self.reader:
                self.reader.viewplan = aim
        if contact:
            choice = contact_action.decide(self.decider, contact)
            self._record("contact_choice", choice, contact, condition=contact)
            self.standing["contact"] = choice
            self.contacts = contact_action.Contacts(choice, self.log, self.instructions)
            if self.reader:
                self.reader.contact_labels = self.contacts.enabled
        memory_plan = relation_memory.extract(self.instructions)
        if memory_plan:
            self.associations = association_actions.Associations(
                memory_plan, self.log, recover_observations=self.recover_observations
            )
            self.log(event="memory_plan", plan=memory_plan)
        signal_plan = event_binding.extract(self.instructions, self.bindings)
        if signal_plan:
            self.signal_actions = event_binding.EventBinding(signal_plan, self.log)
            if self.reader:
                self.reader.badges = signal_plan["allowed"]
            self.log(event="signal_plan", plan=signal_plan)
        protocol = edit_steps.extract(self.instructions)
        if protocol:
            try:
                protocol["placement"] = edit_steps.placement.extract(self.planner, self.instructions)
            except (ValueError, TimeoutError) as err:
                self.log(event="placement_error", error=type(err).__name__)
            self.edits = edit_steps.Edits(protocol, self.log)
            self.edits.forecast_enabled = self.memory is not None
            self.log(event="edit_protocol", plan=protocol)
        try:
            instruction = referent.extract_referent(self.instructions)
        except (TimeoutError, ValueError) as err:
            self.log(event="referent_error", error=type(err).__name__)
        else:
            self.log(event="referent_plan", plan=instruction)
            if instruction:
                self.reference = referent.Reference(instruction, self.log)
        try:
            connection = connectors.extract(self.instructions)
        except (TimeoutError, ValueError) as err:
            self.log(event="path_error", error=type(err).__name__)
        else:
            self.log(event="path_plan", plan=connection)
            if connection:
                self.paths = connectors.Paths(connection, self.log)

    def _fields(self, image, state, measurement):
        delivery, self.direct_form = self.direct_form, None
        if delivery and delivery[0] is state and self.fields.paused_panel is delivery[1]:
            state = delivery[2]
        item = self.fields.observe(image, state, self.speech, self.workers, measurement)
        # A sealed but empty utterance makes speech.ready true. Readbacks may
        # continue, but an old target cannot launch another decision or write.
        endpoint = getattr(self.speech, "latest_final", None)
        if endpoint is not None and not endpoint.text:
            return None
        memory = getattr(self, "memory", None)
        if memory and not item and "field" not in self.jobs and not self.fields.early_copy:
            if self.fields.forecast:
                memory.anticipate(*_copy_input(self.fields, self.fields.forecast[0]),capture=self.fields.forecast_stamp)
            else:
                _recall_copy(memory, self.fields, self.speech)
        early = item is None
        if early:
            item = self.fields.early_copy
        if "field" in self.jobs:
            job, old = self.jobs["field"]
            if not job.done():
                return None
            self.jobs.pop("field")
            result = job.result()
            self.field_choices[old] = result
            self._record("field_choice", result, old)
        if not item or not self.speech.ready or now() > state["expires_ms"]:
            return None
        key = (item["kind"], item.get("column"), item.get("voice"), item["utterance"], self.fields.version)
        if item["kind"] != "finish":
            key += (item["row"], item["value"], item.get("calculation", ""))
        else:
            key += (item["status"], item["count"], item["label"])
        key += (self.speech.revision,)
        if key not in self.field_choices:
            pool = self.workers
            if memory and item["kind"] == "copy":
                pool = memory.route(pool, *_copy_input(self.fields, item))
            self.jobs["field"] = (pool.submit(field_transfer.choose, self.decider, self.fields.plan, item), key)
            if early:
                self.log(event="field_precheck", scope=key)
            return None
        if early:
            return None
        result = self.field_choices[key]
        if result["review"] or result["selection"] != "apply":
            return None
        self.proposed = dict(field=item, area=item["box"], grant=result)
        if item["kind"] == "finish":
            return dict(op="click", source="completed_form", points=[item["point"]])
        return dict(
            op="type",
            source="field",
            value=item["value"],
            points=[item["point"]],
            commit="Enter",
            row=item["row"],
            column=item["column"],
            instruction=item["voice"],
        )

    def _slots(self, image, state):
        item = self.slots.observe(image, state, speech=self.speech)
        if "slot" in self.jobs:
            job, key = self.jobs["slot"]
            if not job.done():
                return None
            self.jobs.pop("slot")
            reply = job.result()
            self._record("slot_choice", reply, key)
            self.slot_choices[key] = reply
        if not item or not self.speech.ready or now() > state["expires_ms"]:
            return None
        key = item["scope"] + (self.speech.revision, item["partial"])
        if key not in self.slot_choices:
            pool = self.workers
            if getattr(self, "memory", None) and item["role"] == "assign":
                pool = self.memory.route(pool, *_slot_input(self.slots, item))
            self.jobs["slot"] = pool.submit(slot_actions.choose, self.decider, self.slots.plan, item), key
            return None
        reply = self.slot_choices[key]
        if reply["review"] or reply["selection"] != item["role"]:
            return None
        self.proposed = dict(slot=item, area=item["box"], grant=reply)
        return dict(
            op="click",
            source="allocation",
            role=item["role"],
            member=item["member"],
            cell=item["cell"],
            speech_revision=self.speech.revision,
            partial=item["partial"],
            version=key[0],
            points=[center(item["box"])],
        )

    def _compare(self, image, state, pairs, report):
        match = self.analogies
        item = match.observe(image, state, pairs, report)
        current = match.click_window.update(state, self.speech, report, pairs, item)
        if "comparison" in self.jobs:
            future, key = self.jobs["comparison"]
            if not future.done():
                return None
            self.jobs.pop("comparison")
            reply = future.result()
            if key[1] == "click":
                visual, revision = match.click_window.requested
                match.click_window.requested = None
                reply["speech_revision"] = revision
                if reply["review"] or reply["selection"] != "click":
                    match.click_window.declined.add((*key[:5], visual))
            self._record("comparison_choice", reply, key)
            if key[1] != "click" or key == current:
                self.comparison_choices[key] = reply
        if not item or now() > state["expires_ms"] or not self.speech.ready:
            return None
        op = item["op"]
        # A different measured object, reference or state requires a new choice.
        if op == "click":
            if not current:
                return None
            key = current
            if (*key[:5], match.generation) in match.click_window.declined:
                return None
        else:
            key = (state["epoch"], op, item["signature"], item.get("tone"), item.get("reference"), match.generation)
        if key not in self.comparison_choices:
            if op == "click":
                match.click_window.requested = match.generation, self.speech.revision
            self.jobs["comparison"] = self.workers.submit(analogy.choose, self.decider, match.plan[op], item), key
            return None
        choice = self.comparison_choices[key]
        if choice["review"] or choice["selection"] != op:
            return None
        self.proposed = dict(comparison=item, area=item["box"], grant=choice)
        return dict(
            op=op,
            points=item["points"],
            source="comparison",
            generation=key[-1],
            confidence=item["confidence"],
        )

    def _association(self, image, state):
        facts = self.associations
        offer = facts.observe(image, state, self.speech, self.workers)
        key = association_actions.scope(offer) if offer else None
        if "association" in self.jobs:
            job, old = self.jobs["association"]
            if not job.done():
                return None
            self.jobs.pop("association")
            result = job.result()
            self._record("association_choice", result, old)
            if old == key or old[0] == "symbol":
                self.association_choices[old] = result
        if not offer:
            return None
        if key not in self.association_choices:
            instruction = facts.plan["answer" if offer["source"] == "association" else "match"]
            self.jobs["association"] = (
                self.workers.submit(association_actions.choose, self.decider, instruction, offer),
                key,
            )
            return None
        result = self.association_choices[key]
        if result["review"] or result["selection"] != "select" or now() > state["expires_ms"]:
            return None
        self.proposed = dict(association=offer, area=offer["box"], grant=result)
        return dict(op="click", source=offer["source"], points=[offer["point"]], evidence_record=offer)

    def _event(self, image, state):
        binding = self.signal_actions
        if state.get("reset"):
            self.event_choices.clear()
            stale = self.jobs.pop("event", None)
            if stale:
                stale[0].cancel()
        candidates = binding.observe(image, state)
        if "event" in self.jobs:
            job, pair = self.jobs["event"]
            if job.done():
                self.jobs.pop("event")
                result = job.result()
                self._record("event_choice", result, pair, pair=pair)
                self.event_choices[pair] = result
        if "event" not in self.jobs:
            for label, (key, _) in binding.legend.items():
                if (key, label) not in self.event_choices:
                    self.jobs["event"] = (
                        self.workers.submit(event_binding.choose, self.decider, binding.plan, key, label),
                        (key, label),
                    )
                    break
        if now() > state["expires_ms"] or not self.speech.ready:
            return None
        for item in candidates:
            decision = self.event_choices.get((item["key"], item["label"]))
            if not decision or decision["review"] or decision["selection"] != "respond":
                continue
            self.proposed = dict(signal=item["id"], grant=decision)
            return dict(
                op="press", value=key_name(item["key"]), source="visual_event", signal=item["id"], label=item["label"]
            )
        return None

    def _edit(self, image, state):
        offer = self.edits.observe(image, state, self.speech)
        candidate = offer or self.edits.early_confirmation
        memory = getattr(self, "memory", None)
        if memory and not candidate and self.edits.forecast and "edit" not in self.jobs:
            memory.anticipate(*_edit_input(self.edits.forecast))
        if "edit" in self.jobs:
            job, old = self.jobs["edit"]
            if not job.done():
                return None
            self.jobs.pop("edit")
            result = job.result()
            self._record("edit_choice", result, old)
            self.edit_choices[old] = result
        if not candidate or not self.speech.ready or now() > state["expires_ms"]:
            return None
        key = tuple(candidate.get(k) for k in ("request", "option", "action", "label", "uid", "revision", "target"))
        binding = candidate.get("binding") or {}
        if binding.get("caption") and candidate["action"] == "confirm":
            scope = (
                candidate["revision"], self.speech.revision, state["epoch"], tuple(candidate["box"]),
                binding["id"], binding["caption"],
            )
            key = (*key[:5], scope, candidate["target"])
        if key not in self.edit_choices:
            args = ()
            if candidate.get("language_check"):
                if not self.edits.returned:
                    return None
                args = (self.edits.returned,)
            pool = self.workers
            if memory and not args:
                pool = memory.route(pool, *_edit_input(candidate))
            self.jobs["edit"] = pool.submit(edit_steps.decide, self.decider, candidate, *args), key
            return None
        if not offer:
            return None
        result = self.edit_choices[key]
        operation = "drag" if offer["action"] == "place" else "click"
        if result["review"] or result["selection"] != operation:
            return None
        self.proposed = dict(edit=offer, area=offer["box"], grant=result)
        return dict(
            op=operation,
            source="edit",
            target=offer["target"],
            role=offer["action"],
            label=offer["label"],
            points=offer.get("points") or [center(offer["box"])],
        )

    def _connect(self, image, state, geometry):
        offer = self.paths.observe(image, state, geometry=geometry)
        if "connection" in self.jobs:
            job, old = self.jobs["connection"]
            if not job.done():
                return None
            self.jobs.pop("connection")
            result = job.result()
            self._record("path_choice", result, old)
            self.path_choices[old] = result
        if not offer or now() > state["expires_ms"] or not self.speech.ready:
            return None
        ident, gap, choices = offer
        key = tuple((name, desc) for name, (desc, _) in choices.items())
        if key not in self.path_choices:
            self.jobs["connection"] = (
                self.workers.submit(connectors.select, self.decider, self.paths.plan, dict(key)),
                key,
            )
            return None
        reply = self.path_choices[key]
        selected = reply["selection"]
        if reply["review"] or selected not in choices:
            return None
        points = choices[selected][1]
        if any(not (0 <= x < state["width"] and 0 <= y < state["height"]) for x, y in points):
            return None
        self.proposed = dict(
            grant=reply,
            connection=(ident, gap),
            area=[gap["start"][0], min(y for _, y in points) - 2, gap["end"][0], max(y for _, y in points) + 3],
        )
        return dict(op="drag", source="connection", points=points, relation=ident, shape=selected)

    def _reference(self, image, state):
        ref = self.reference
        current = ref.observe(image, state)
        if "referent" in self.jobs:
            job, old = self.jobs["referent"]
            if not job.done():
                return None
            self.jobs.pop("referent")
            result = job.result()
            self._record("referent_choice", result, old)
            self.reference_choices[old] = result
        if not current or not self.speech.ready or now() > state["expires_ms"]:
            return None
        key = current["prompt"]
        if key not in self.reference_choices:
            self.jobs["referent"] = self.workers.submit(referent.select, self.decider, ref.plan, key), key
            return None
        choice = self.reference_choices[key]
        if choice["review"] or choice["selection"] != "select":
            return None
        self.proposed = dict(referent=current["token"], area=current["box"], grant=choice)
        return dict(op="click", source="relation", points=[center(current["box"])], observation=current)

    def _request(self, state):
        last = self.speech.current
        if last and 0 <= state["ms"] - last.end_ms < 6000:
            return last.text
        return ""

    def _hold_veto(self, final):
        """An expired cancellation cannot turn a prior screen heading into a new order."""
        plan = self.gesture
        if final and final.text and not request_veto(
            final.text, plan["targets"], excluded=plan["release"] + plan["avoid"]
        ):
            return False
        self.cancelled = True
        self.last_voice = final.id if final else None
        self.released.clear()
        return True

    def _locate(self, state):
        if not self.speech.ready or state["phase"] == "baseline":
            return None
        request = self._request(state)
        plan = self.gesture
        if request and self._hold_veto(self.speech.current):
            return None
        result = locate(state, plan["targets"], request, excluded=plan["release"] + plan["avoid"])
        if self.cancelled:
            if (
                not result
                or not request
                or self.speech.sentences[-1].id == self.last_voice
                or result["source"] != "speech"
            ):
                return None
            self.cancelled = False
        return result

    def _reacquire(self, state, image):
        if self.cancelled:
            self.released.clear()
            return None
        request = self._request(state)
        result = self.released.observe(image, state, self.speech.revision, request, now())
        if not result:
            return None
        view, expected = result
        if self._locate(view) != expected:
            return None
        obj = next(o for o in view["objects"] if o["id"] == expected["target"])
        if not occluded_request(view, self.gesture, expected, obj["box"], request):
            return None
        self.log(event="relocated", target=obj["id"], **obj["evidence"]["relocated_text"])
        return expected

    def _follow_request(self, state, image):
        preview = not self.speech.ready
        if preview:
            self.released.clear()
            last = self.speech.sentences[-1] if self.speech.sentences else None
            if not last or last.final or not 0 <= state["ms"] - last.end_ms < 1000:
                return None
            match = locate(
                state, self.gesture["targets"], last.text, excluded=self.gesture["release"] + self.gesture["avoid"]
            )
            if not match or match["source"] != "speech":
                return None
        else:
            match = self._locate(state) or self._reacquire(state, image)
        if not match:
            return None
        # Cache the semantic decision only. A current, unambiguous match is required on every tick.
        key = (match["source"], match["label"], match["evidence"])
        if "tracking" in self.jobs:
            job, old, speculative = self.jobs["tracking"]
            if not job.done():
                return None
            self.jobs.pop("tracking")
            result = job.result()
            self._record("tracking_choice", result, old, speculative=speculative)
            self.tracking_choices[old] = result
        if key not in self.tracking_choices:
            self.jobs["tracking"] = self.workers.submit(select_hold, self.decider, self.gesture, match), key, preview
            return None
        if preview:
            return None
        response = self.tracking_choices[key]
        if response["review"] or response["selection"] != "follow":
            return None
        action = dict(op="follow", target=match["target"], label=match["label"], source="matched_text")
        points = bind(action, state, state, self.speech.revision, self.speech.revision, now())
        if isinstance(points, str):
            return None
        box = next(o["box"] for o in state["objects"] if o["id"] == match["target"])
        tracker = Tracker(image, box, state["ms"], state["epoch"], state["seq"])
        if match["source"] == "speech":
            tracker.caption = CaptionProof(state, image, match, self.speech.revision)
            tracker.caption.history = getattr(self,"holding_rows",None)
        # Store only appearance from an original authorized match. Never
        # publish it into the shared stream or use it as a future coordinate.
        self.released.remember(image, state, match, self.speech.revision, now())
        self.proposed = dict(tracking=(match, tracker), grant=response)
        return dict(**action, points=points)

    def _continue(self, state, image):
        action, source, ref, tracking = self.follow
        if not self.speech.ready:
            return "new_speech"
        pts = bind(action, state, source, self.speech.revision, ref, now())
        if tracking is None or isinstance(pts, str) and pts not in ("changed", "lost", "reacquired"):
            return pts
        match, tracker = tracking
        caption = getattr(tracker, "caption", None)
        if caption:
            caption.observe(state, image, self.speech.revision, getattr(self, "caption_delivery", None))
        current = self._locate(state)
        if self.cancelled or current and current != match:
            return "binding_changed"
        box = tracker.update(image, state["ms"], state["epoch"], state["seq"])
        if current and not isinstance(pts, str):
            return pts
        if not box:
            return "tracking_" + tracker.reason
        if not occluded_request(state, self.gesture, match, box, self._request(state), caption=caption):
            return "request_unconfirmed"
        if caption and getattr(caption, "legend",False):
            self.log(event="static_guide",seq=state["seq"],hold_start=caption.start[0])
        if caption and caption.corroborated:
            self.log(event="caption_corroborated", seq=state["seq"], hold_start=caption.start[0])
        if __package__:
            from .continuous_target import FollowMotion
        else:
            from continuous_target import FollowMotion

        # The tracker is created only for this hold. Velocity cannot carry
        # across a release, a new target, or a failed current observation.
        if not hasattr(tracker, "hold_motion"):
            tracker.hold_motion = FollowMotion()
        if isinstance(pts, str) and pts in ("changed", "reacquired"):
            point = center(box)
        else:
            point = tracker.hold_motion.update(state, tracker, self.gesture, match)
        if now() > state["expires_ms"]:
            return "stale_frame"
        self.log(event="perimeter", seq=state["seq"], support=tracker.support, box=box,
                 center=center(box), point=point)
        return [point]

    def _wait_cue(self, state, reason):
        if reason != "deciding" and (recovery := getattr(self, "_cue_recovery", None)):
            recovery.veto(self)
        if reason != self.cue_wait:
            self.log(event="cue_wait", seq=state["seq"], reason=reason)
            self.cue_wait = reason

    def _cue_menu(self, options, *, preview=False):
        spoken = bool(options and options[0][0]["heard"])
        utterance = normalized(self.speech.sentences[-1].text) if spoken else ""
        key = (tuple((e["meaning"], e["key"], o["text"] if o else "", e["heard"]) for e, o in options), utterance)
        if "cue" in self.jobs:
            job, old, speculative = self.jobs["cue"]
            if job.done():
                self.jobs.pop("cue")
                result = job.result()
                self._record("cue_choice", result, old, speculative=speculative)
                self.responses[old] = result
        if key not in self.responses and "cue" not in self.jobs and (preview or self.speech.ready):
            self.jobs["cue"] = self.workers.submit(select_cue, self.decider, options, utterance), key, preview
        return None if preview else self.responses.get(key)

    def _invalidate_cues(self, state, events, *, visual_break):
        Recovery.cancel(self)
        self._cue_boundary = CueBoundary(state, events, self._cue_boundary)
        if self.label_proof:
            self.label_proof = SplitLabelProof.build(self.bindings, self.instructions)
        self.responses.clear()
        old = self.jobs.pop("cue", None)
        if old:
            old[0].cancel()
        if (visual_break or not getattr(self, "cue_recovery_enabled", False)
                or any(e["kind"] == "error" for e in events)):
            self.cycles.clear()
        quarantine = Recovery(self, state)
        self._cue_recovery = quarantine if quarantine.keys else None

    def _shortcut(self, state, image):
        boundary = getattr(self, "_cue_boundary", None)
        if boundary:
            boundary.refresh(self, state)
        self.shortcut_guard.observe(image, state, self.bindings)
        if self.label_proof:
            self.label_proof.observe(image, state)
        self.cycles = {k: c for k, c in self.cycles.items() if c.epoch == state["epoch"]}
        for k, c in self.cycles.items():
            before = c.reason, c.away, c.ready
            c.observe(image, state)
            if before != (c.reason, c.away, c.ready):
                self.log(
                    event="cycle",
                    key=k,
                    seq=state["seq"],
                    id=c.identity,
                    reason=c.reason,
                    ready=c.ready,
                    away=c.away,
                    age_ms=round(state["ms"] - c.read_ms),
                )
        self.cycles = {k: c for k, c in self.cycles.items() if c.can_track}
        recovery = getattr(self, "_cue_recovery", None)
        if recovery and not recovery.observe(self, state):
            self._cue_recovery = recovery = None
        if not self.bindings or state["phase"] == "baseline":
            return None
        pending = not self.speech.ready
        confirmed = None
        entries = self.bindings
        if pending:
            # A separate onset may share a poll with a confirmed instruction.
            # Never let that onset authorize a new choice or overwrite a final
            # with an unrelated partial. Only a cached, explicitly urgent action
            # may use this narrow boundary, before any further words arrive.
            latest = next((u for u in reversed(self.speech.sentences) if u.final), None)
            targeted = [e for e in self.bindings if e["heard"] and latest and spoken_match(e, latest.text)]
            if targeted and 0 <= state["ms"] - latest.end_ms < 3000:
                if (
                    getattr(self.speech, "confirmed_before_onset", None) is not latest
                    or state.get("reset")
                    or state["ms"] - latest.end_ms > 200
                    or not all(
                        re.search(r"\b(immediately|instantly|right away)\b", e["meaning"], re.I) for e in targeted
                    )
                ):
                    return self._wait_cue(state, "confirmed_request_pending")
                entries, confirmed, pending = targeted, latest, False
        if pending and self.speech.sentences and not self.speech.sentences[-1].final:
            # Speculation is read-only. A changed final text, menu or screen
            # binding will be checked independently before any action can run.
            previews = cue_options(
                [b for b in self.bindings if b["heard"]],
                state,
                self.speech,
                self.instructions,
                preview=True,
                proof=self.label_proof,
            )
            if boundary:
                previews = boundary.fresh(previews, state, self.speech)
            if previews:
                self._cue_menu(previews, preview=True)
                return self._wait_cue(state, "speculative_only")
        if pending and not (self.cycles and continuing_visual(self.speech, self.bindings)):
            return self._wait_cue(state, "speech_pending")
        options = cue_options(
            entries,
            cue_state(state, self.cycles),
            self.speech,
            self.instructions,
            confirmed=confirmed,
            proof=self.label_proof,
        )
        if boundary:
            options = boundary.fresh(options, state, self.speech)
        if pending:
            options = [
                (e, o)
                for e, o in options
                if not e["heard"]
                and e["key"] in self.cycles
                and self.cycles[e["key"]].ready
                and o
                and o["status"] == "visual_return"
            ]
        # An explicitly addressed, current instruction preempts background controls.
        if any(e["heard"] for e, _ in options):
            options = [(e, o) for e, o in options if e["heard"]]
        elif not pending and (last := confirmed or self.speech.current):
            if (
                last.final
                and 0 <= state["ms"] - last.end_ms < 3000
                and any(e["heard"] and spoken_match(e, last.text) for e in self.bindings)
            ):
                return self._wait_cue(state, "unbound_spoken_request")
        if not options:
            return self._wait_cue(state, "no_grounded_cue")
        restoring = False
        if recovery:
            independent = [(e, o) for e, o in options if e["key"].casefold() not in recovery.keys]
            if independent:
                recovery.veto(self)
                options = independent
            else:
                restoring = True
        if restoring:
            if not recovery.ready(self, state, options):
                return self._wait_cue(state, "await_cue_recovery")
            reply = recovery.decide(self, options, select_cue)
        else:
            reply = self._cue_menu(options)
        if reply is None:
            return self._wait_cue(state, "uncached_during_speech" if pending else "deciding")
        if reply["review"] or reply["selection"] == "wait" or now() > state["expires_ms"]:
            return self._wait_cue(state, "pro_wait" if reply["review"] or reply["selection"] == "wait" else "expired")
        e, obj = options[int(reply["selection"])]
        if self.shortcut_guard.veto(e["key"]):
            return self._wait_cue(state, "group_disabled")
        ident = (e["key"], self.speech.sentences[-1].id if e["heard"] else (state["epoch"], obj["id"]))
        if not e["heard"]:
            cycle = self.cycles.get(e["key"])
            if cycle and cycle.suspended:
                return self._wait_cue(state, "renewing_evidence")
            repeated = bool(
                re.search(r"\b(whenever|repeatedly|every time|each time|keep pressing)\b", e["meaning"], re.IGNORECASE)
            )
            if ident in self.issued and not (repeated and cycle and cycle.ready):
                return self._wait_cue(state, "previously_issued")
            if cycle and state["ms"] - cycle.ms < 400 and not cycle.ready:
                return self._wait_cue(state, "cooldown")
            cycle = VisualCycle(image, obj, state) if repeated else None
        elif ident in self.issued:
            return self._wait_cue(state, "speech_consumed")
        else:
            cycle = None
        self.proposed = dict(cue=ident, cycle=cycle, grant=reply)
        if confirmed is not None:
            self.log(event="priority_final", seq=state["seq"], uid=confirmed.id, decision_id=reply["decision_id"])
        self.cue_wait = None
        command = dict(op="press", value=key_name(e["key"]), source="cue", evidence=obj["id"] if obj else None)
        if restoring:
            recovery.reserved = state["seq"]
            command["cue_recovery"] = True
        return command

    def _read(self, image, state):
        self.caption_delivery = None
        self.direct_form = None
        for k, fn in self.readers.items():
            rescan = getattr(getattr(self.fields, "recovery", None), "rescan", None) if k == "text" else None
            recovery = (
                self.associations if k == "text" and getattr(self, "recover_observations", False) else None
            )
            if k in self.jobs:
                fut, sample = self.jobs[k]
                if not fut.done():
                    continue
                self.jobs.pop(k)
                batch = fut.result()
                rows = batch.rows if isinstance(batch, field_rescan.Batch) else batch
                n = self.stream.annotate(sample, rows, kind=k)
                if rescan and isinstance(batch, field_rescan.Batch):
                    rescan.submit(state, sample, batch, self.stream.accepted_text(sample) if n else ())
                if recovery and recovery.submit_fresh(image, state, self.speech, sample, self.stream.accepted_text, rows):
                    self.deadlines[k] = state["ms"]
                if k == "text" and getattr(self, "gesture", None):
                    self.caption_delivery = sample, self.stream.accepted_text(sample) if n else (), rows
                if k == "text" and (table := getattr(getattr(self.fields, "recovery", None), "table", None)):
                    table.submit(state, sample, self.stream.accepted_text(sample) if n else (), rows)
                if self.label_proof and k == "text":
                    self.label_proof.submit(sample, self.stream.accepted_text(sample) if n else (), rows)
                if self.signal_actions and k == "text" and n:
                    self.signal_actions.submit_text(state, sample, self.stream.accepted_text(sample), rows)
                if k == "text" and (observer := getattr(self.fields, "_reception", None)):
                    observer.stage(state, sample, self.stream.accepted_text(sample) if n else (), rows)
                if k == "text" and n and (panel := getattr(self.fields, "paused_panel", None)):
                    view = panel.delivery(state, sample, self.stream.accepted_text(sample), rows)
                    if view:
                        self.direct_form = state, panel, view
                if self.edits and k == "text":
                    self.edits.submit_text(sample, rows, n)
                if self.slots and k == "text" and (sample.stream, sample.epoch) == (state["stream"], state["epoch"]):
                    # The asynchronous OCR result belongs to the audio context
                    # at image capture, never the revision at delivery.
                    if self.slot_capture and self.slot_capture[0] is sample:
                        _, audio, voice = self.slot_capture
                        self.slots.submit(sample, rows, self.workers, audio=audio, voice=voice)
                if k == "text":
                    self.slot_capture = None
                self.log(
                    event=k,
                    seq=sample.seq,
                    received=state["seq"],
                    accepted=n,
                    total=len(rows),
                    elapsed_ms=round(state["ms"] - sample.ms),
                    observed=[r.get("text") or r.get("label") for r in rows],
                    boxes=[list(map(int, r["box"])) if r.get("box") is not None else None for r in rows],
                )
            if state["ms"] >= self.deadlines.get(k, 0):
                sample = self.stream.sample(image)
                if recovery and self.reader is not None and recovery.begin_fresh(state, self.speech):
                    # The retry must recognize the new image even when the previous crop was identical.
                    fn = Reader(self.reader.engine).read
                if self.slots and k == "text":
                    self.slot_capture = (
                        sample, self.speech.discontinuities, self.speech.revision if self.speech.ready else None,
                    )
                if rescan and rescan.request and self.reader is not None:
                    future = self.workers.submit(field_rescan.read, fn, self.reader.engine, rescan.request, sample)
                else:
                    future = self.workers.submit(fn, sample.image)
                self.jobs[k] = future, sample
                self.deadlines[k] = sample.ms + (420 if k == "text" else 3000)
                if k == "text" and self.readback_scans:
                    self.readback_scans -= 1
                    if self.readback_scans:
                        self.deadlines[k] = sample.ms

    def reserve_visible(self, command):
        """After transport validation, before the last veto. No readback or action grant."""
        proposal = self.proposed
        if (
            not self.memory or not proposal or "field" not in proposal or "reservation" in proposal
            or command.get("source") != "field" or command["op"] != "type"
            or not self.fields.forecast or not self.fields.forecast_stamp
            or not self.speech.current or now() + 5 > self.latest["expires_ms"]
        ):
            return False
        current, following = self.fields.forecast
        grant = proposal.get("grant", {})
        item = proposal["field"]
        expected = ("copy", item["column"], item["voice"], item["utterance"], self.fields.version,
                    item["row"], item["value"], "", self.speech.revision)
        if (
            not following or grant.get("selection") != "apply" or grant.get("review") is not False
            or self.field_choices.get(expected) is not grant
            or any(item.get(k) != v for k, v in current.items())
            or any(command.get(k) != current[k] for k in ("row", "column", "value"))
            or command.get("instruction") != current["voice"]
            or current["voice"] != self.speech.current.id
            or any(following[k] != current[k] for k in ("voice", "column", "utterance"))
            or following["row"] == current["row"]
        ):
            return False
        fact = self.memory.reserve(*_copy_input(self.fields, following), capture=self.fields.forecast_stamp)
        if fact:
            proposal["reservation"] = fact
            return True
        return False

    def receipt(self, command, *, sent):
        """Commit only dispatched commands. A transport receipt is not proof of task success."""
        proposal, self.proposed = self.proposed, None
        if command["op"] == "release":
            if sent and command.get("reason") == "tracking_expired" and self.speech.ready and not self.cancelled:
                self.released.release(self.latest, self.speech.revision, self._request(self.latest), now())
            else:
                self.released.clear()
        elif not sent:
            self.released.clear()
            if proposal and "reservation" in proposal:
                self.memory.withdraw(proposal["reservation"])
        if not sent or proposal is None:
            return
        state = self.latest
        if "utterance" in proposal:
            self.answered.add(proposal["utterance"])
        if "referent" in proposal:
            self.reference.consumed = proposal["referent"]
        if "connection" in proposal:
            self.paths.receipt(*proposal["connection"], state["ms"])
        if "edit" in proposal:
            self.edits.receipt(proposal["edit"])
        if "signal" in proposal:
            self.signal_actions.receipt(proposal["signal"])
        if "association" in proposal:
            self.associations.receipt(proposal["association"])
        if "contact" in proposal:
            self.contacts.sent.add(proposal["contact"])
        if "alignment" in proposal:
            self.alignment.receipt(proposal["alignment"])
        if "comparison" in proposal:
            self.analogies.receipt(proposal["comparison"])
            if self.slots and command["op"] == "drag" and command["points"] == proposal["comparison"]["points"]:
                self.slots.moved(proposal["comparison"], state, self.speech)
        if "slot" in proposal:
            item = proposal["slot"]
            self.slots.session.receipt(item, state)
            if getattr(self, "memory", None) and item["role"] == "select":
                # The assignment was observed before selection. The hypothetical
                # next question is unusable until the live selection is read back.
                self.memory.anticipate(*_slot_input(self.slots, dict(item, role="assign")))
        if "sound" in proposal:
            self.sounds.last_end = proposal["sound"]
        if "field" in proposal:
            forecast = self.fields.forecast if getattr(self, "memory", None) else None
            self.fields.receipt(proposal["field"])
            if forecast and forecast[1] and "reservation" not in proposal and all(
                proposal["field"].get(k) == v for k, v in forecast[0].items()
            ):
                self.memory.anticipate(*_copy_input(self.fields, forecast[1]),capture=self.fields.forecast_stamp)
            if command["op"] == "type":
                self.readback_scans = 2
                self.deadlines.pop("text", None)
        if "cue" in proposal:
            ident = proposal["cue"]
            self.issued[ident] = state["ms"]
            if proposal["cycle"] is not None:
                self.cycles[ident[0]] = proposal["cycle"]
                self.shortcut_guard.sent(proposal["cycle"], state)
        if "signature" in proposal:
            self.repeats.add(proposal["signature"])
        if command["op"] == "follow":
            self.follow = command, state, self.speech.revision, proposal.get("tracking")
        self.history.append(dict(op=command["op"], target=command.get("target"), value=command.get("value")))
        self.pending = state, now(), proposal.get("area", command.get("target", command.get("evidence")))

    def _retire_comparison(self):
        # An abandoned measurement cannot update a decision. Its worker
        # still owns the scratch buffers until the job has actually ended.
        for job in self.late_comparison:
            if not job.cancelled():
                job.result()
        self.late_comparison = ()

    def tick(self, image, ms, events):
        if self.stop:
            return None
        if self.proposed is not None:
            raise RuntimeError("previous command requires an explicit transport receipt")
        self.speech.update(events)
        if self.gesture and events:
            # A revision can end an existing hold before _locate runs.
            # Silence and an unfinished replacement also invalidate the old cue.
            self._hold_veto(self.speech.latest_final)
        # The independent geometry pass consumes exactly this image and joins
        # before dispatch. No queue of prior screen states can build up.
        surface_job = self.workers.submit(measure_surfaces, image) if self.paths is not None else None
        grid_job = self.workers.submit(measure_grid, image) if self.fields is not None else None
        compare = self.analogies
        deferred = None
        recovering = bool(self.late_comparison)
        if recovering:
            if all(job.done() for job in self.late_comparison):
                self._retire_comparison()
                compare.interrupt()
            else:
                compare = None
                deferred = "busy"
        elif compare is not None and self.slots is not None and not self.recheck_comparison:
            # A finished placement decision will be consumed this tick.
            # Run the conflict scan on this very image instead of waiting
            # another tick for an offer. No decision is read or granted here.
            request = self.jobs.get("slot")
            due = (
                request and self.speech.ready and request[0].done()
                and request[1][2] == "assign" and request[1][-2] == self.speech.revision
            )
            if not due and (not compare.due(image, ms) or self.slots.reading_grid(image, ms)):
                compare = None
        self.recheck_comparison = False
        pairs_job = self.workers.submit(compare.measure, image) if compare is not None else None
        palette_job = self.workers.submit(compare.stream.feed, image, ms) if compare and compare.stream else None
        prior = self.latest
        state = self.latest = self.stream.feed(image, ms)
        self._begin_frame(state)
        self._read(image, state)
        if self.gesture and (window:=getattr(self,"holding_rows",None)):
            if any(e["kind"] in ("gap","error") for e in events):
                window.reset()
            window.update(state,image,getattr(self,"caption_delivery",None))
        geometry = None if surface_job is None else surface_job.result()
        measurement = None if grid_job is None else grid_job.result()
        if pairs_job is not None and self.slots is not None:
            jobs = (pairs_job, palette_job) if palette_job else (pairs_job,)
            if not all(job.done() for job in jobs):
                # When the current evidence expires, release the foreground
                # loop. Never start a second scan while this one is running.
                budget = max(0, state["expires_ms"] - now()) / 1000
                if wait(jobs, timeout=budget).not_done:
                    self.late_comparison = jobs
                    compare = pairs_job = palette_job = None
                    deferred = "deadline"
        pairs = None if pairs_job is None else pairs_job.result()
        report = None if palette_job is None else palette_job.result()
        self.compare_sample = None
        if self.analogies is not None:
            measured = self.analogies.measurements
            self.compare_sample = dict(
                scanned=compare is not None,
                examined=len(measured.values) if compare else 0,
                reused=measured.hits if compare else 0,
                deferred=deferred,
                recovering=recovering,
            )
        if not any(
            (
                self.gesture,
                self.paths,
                self.edits,
                self.signal_actions,
                self.contacts,
                self.alignment,
                self.sounds,
                self.fields,
                self.associations,
                self.reference,
                self.analogies,
                self.slots,
            )
        ):
            self.visual_history.update(image, state)
        if self.pending:
            previous, stamp, target = self.pending
            if state["seq"] > previous["seq"]:
                area = (
                    target
                    if isinstance(target, list)
                    else next((o["box"] for o in previous["objects"] if o["id"] == target), None)
                )
                touched = area and any(
                    x < area[2] and y < area[3] and r > area[0] and b > area[1] for x, y, r, b in state["recent"]
                )
                self.log(
                    event="readback",
                    source=previous["seq"],
                    seq=state["seq"],
                    status="local_change" if touched and not state["reset"] else "unknown",
                    latency_ms=state["ms"] - stamp,
                )
                self.pending = None
        interrupted = any(e["kind"] in ("gap", "error") for e in events)
        if self.bindings:
            visual_break = prior is not None and (
                bool(state.get("reset")) or (prior["stream"], prior["epoch"]) != (state["stream"], state["epoch"])
            )
            if interrupted or visual_break:
                self._invalidate_cues(state, events, visual_break=visual_break)
        if interrupted:
            if self.gesture:
                self.cancelled = True
                self.released.clear()
            if self.associations:
                for event in events:
                    if event["kind"] in ("gap", "error"):
                        self.associations.interrupt(state, event)
        if self.follow:
            pts = self._continue(state, image)
            if isinstance(pts, str):
                self.follow = None
                return {"op": "release", "reason": pts}
            return dict(op="move", points=pts)
        routes = [
            (self.reference, self._reference, ()),
            (self.paths, self._connect, (geometry,)),
            (self.edits, self._edit, ()),
            (self.signal_actions, self._event, ()),
            (self.associations, self._association, ()),
            (compare, self._compare, (pairs, report)),
            (self.slots, self._slots, ()),
            (self.fields, self._fields, (measurement,)),
        ]
        if (
            self.contacts is not None
            or self.alignment is not None
            or self.sounds is not None
            or any(capability is not None for capability, _, _ in routes)
        ):
            # Each interaction is authorized and evaluated independently. An
            # inactive observer cannot suppress evidence from another channel.
            # A conflict is not permission to send both or guess an ordering.
            grounded = []
            for capability, observe, extra in routes:
                if capability is not None:
                    action = observe(image, state, *extra)
                    if action:
                        grounded.append((action, self.proposed))
                        self.proposed = None
            if self.contacts is not None:
                hit = self.contacts.propose(image, state, now)
                if hit:
                    grounded.append(
                        (
                            dict(op="press", value=hit["value"], source="contact"),
                            dict(contact=hit["identity"], area=hit["box"], grant=self.standing.get("contact")),
                        )
                    )
            if self.alignment:
                offer = self.alignment.observe(image, state, now, speech=self.speech)
                if offer and self.speech.ready:
                    grounded.append(
                        (
                            dict(op="drag", source="alignment", points=offer["points"]),
                            dict(alignment=offer, area=offer["area"], grant=self.standing.get("alignment")),
                        )
                    )
            if self.sounds:
                match = self.sounds.observe(state, now)
                if match:
                    grounded.append(
                        (
                            dict(
                                op="press",
                                source="audio_match",
                                value=key_name(self.sounds.rule["key"]),
                                confidence=match["confidence"],
                            ),
                            dict(sound=match["end_ms"], grant=self.standing.get("sound")),
                        )
                    )
            if self.edits is not None and self.edits.paused:
                return None
            if recovering or deferred:
                # Process other observations, but require two new scans
                # for a conflict check before dispatch can resume.
                self.recheck_comparison = True
                return None
            if grounded and self.analogies is not None and compare is None:
                # Revalidate all observers together on a fresh frame. Never
                # treat a deferred measurement as evidence of no conflict.
                self.analogies.wake()
                self.recheck_comparison = True
                return None
            if len(grounded) == 1 and now() <= state["expires_ms"]:
                action, self.proposed = grounded[0]
                return action
            if len(grounded) > 1:
                self.log(event="conflict", seq=state["seq"], sources=[a["source"] for a, _ in grounded])
            return None
        if any(e["visible"] or e["heard"] for e in self.bindings):
            command = self._shortcut(state, image)
            if command or (not self.pointer and all(e["visible"] or e["heard"] for e in self.bindings)):
                return command
        if self.gesture:
            return self._follow_request(state, image)
        suspended, command = self._recall(image, state)
        if suspended:
            return command
        request = self._request(state)
        voice_id = self.speech.current.id if request else None
        if "plan" in self.jobs:
            future, source, ref, origin = self.jobs["plan"]
            if not future.done():
                return None
            self.jobs.pop("plan")
            try:
                result = future.result()
            except Exception as e:
                self.log(event="plan_error", error=type(e).__name__, seq=source["seq"])
                self.deadlines["plan"] = ms + 500
                return None
            self._record(
                "decision", result, (source["epoch"], source["seq"], ref), seq=source["seq"], received=state["seq"]
            )
            if "skip" in result or result.get("review"):
                return None
            if voice_id != origin or (origin is not None and now() - self.speech.current.end_ms >= 6000):
                self.log(event="rejected", reason="changed_or_expired_request")
                return None
            action = result["action"]
            if action["op"] == "observe":
                return None
            reason = reject_reason(action, state, self.instructions)
            if reason:
                self.log(event="rejected", reason=reason)
                return None
            points = bind(action, state, source, self.speech.revision, ref, now())
            if isinstance(points, str) or not self.speech.ready:
                self.log(event="rejected", reason=points if isinstance(points, str) else "unfinished_speech")
                return None
            signature = (
                state["epoch"],
                voice_id,
                action["op"],
                action.get("target"),
                action.get("destination"),
                action.get("value"),
            )
            if signature in self.repeats:
                self.log(event="rejected", reason="unconfirmed_repeat")
                return None
            self.proposed = dict(signature=signature, grant=result)
            return {**action, "points": points}
        if (
            state["phase"] != "baseline"
            and self.speech.ready
            and ms >= self.deadlines.get("plan", 0)
            and (not self.readers or any(o["evidence"] for o in state["objects"]) or request)
        ):
            observation = compact(state, [request] if request else [], self.instructions)
            observation["session"] = "Already running. Start was clicked once before capture."
            self.log(event="plan", seq=state["seq"], observation=observation)
            fut = self.workers.submit(
                choose, self.planner, self.decider, self.instructions, observation, list(self.history)
            )
            self.jobs["plan"] = fut, state, self.speech.revision, voice_id
            self.deadlines["plan"] = ms + 750
        return None

    def close(self):
        self.stop = True
        if getattr(self, "memory", None):
            self.memory.close()
            self.log(event="decision_preparation", counts=dict(self.memory.stats))
        self.workers.shutdown(wait=True, cancel_futures=True)
        if callable(flush := getattr(getattr(self, "contacts", None), "flush", None)):
            flush()
        if callable(flush := getattr(getattr(self, "analogies", None), "flush", None)):
            flush()
        self._retire_comparison()
