"""Compose visible relationships, amendments and click proposals in one session."""

from __future__ import annotations

import re
from math import isfinite

import cv2 as cv
from freefall.perception.visual_pairs import visual_pairs

if __package__:
    from .action_trace import association_scope
    from .relation_memory import Memory, terms, interpret
else:
    from action_trace import association_scope
    from relation_memory import Memory, terms, interpret


def scope(offer):
    """Text decisions expire with their facts. A symbol is a standing instruction."""
    if offer["source"] == "association":
        return association_scope(offer)
    return tuple(offer.get(k) for k in ("source", "key", "value", "observed_value", "criterion"))


def _slot(glyph, regions):
    """Find an enclosing member of a repeated family, with no positional prior."""
    x, y, r, b = glyph
    proposals = []
    for index, row in enumerate(regions):
        l, t, u, v = row["box"]
        width, height = u - l, v - t
        if not (l <= x < r <= u and t <= y < b <= v and width * height > 2 * (r - x) * (b - y)):
            continue
        if abs(l + u - x - r) > 0.45 * width or abs(t + v - y - b) > 0.45 * height:
            continue
        peers = []
        for j, other in enumerate(regions):
            a, m, c, n = other["box"]
            if j == index or abs((c - a) / width - 1) > 0.18 or abs((n - m) / height - 1) > 0.18:
                continue
            if (abs(a - l) >= 0.9 * width and abs(m - t) < 0.22 * height) or (
                abs(m - t) >= 0.9 * height and abs(a - l) < 0.22 * width
            ):
                peers.append(j)
        if peers:
            proposals.append((len(peers), width * height, row["box"]))
    return max(proposals)[2] if proposals else None


def counterpart(image, state):
    regions = state["regions"]
    report = visual_pairs(image, regions, limit=48)
    hits = []
    for match in report["matches"]:
        slots = [_slot(g, regions) for g in match["glyph_boxes"]]
        if slots.count(None) != 1:
            continue
        dest = slots[1 - slots.index(None)]
        x, y, r, b = dest
        ref = match["glyph_boxes"][slots.index(None)]
        if x <= (ref[0] + ref[2]) / 2 <= r and y <= (ref[1] + ref[3]) / 2 <= b:
            continue
        hits.append(dict(box=dest, point=[(x + r) // 2, (y + b) // 2], reference=ref, score=match["score"]))
    return hits[0] if len(hits) == 1 else None


def choose(decider, instruction, offer):
    if offer["source"] == "association":
        context = f"Current request: {offer['key']}. Confirmed associated value: {offer['value']}. "
        if offer.get("criterion") == "phrase_complement":
            context += (
                "The request states a quantity. Its item name matches exactly one visible label: "
                + offer["observed_value"]
                + ". Choose only if this names the requested item."
            )
        elif offer.get("criterion") == "visual_and_text":
            context += (
                f"The visible label '{offer['observed_value']}' differs by one character or space. "
                "Its icon and the stored example for the value are unique mutual matches."
            )
        else:
            context += "A unique matching control is visible."
        action = "Select " + offer.get("observed_value", offer["value"]) + " for " + offer["key"]
    else:
        context = "The current reference symbol matches exactly one symbol in the visible group of controls."
        action = "Click the control with the matching symbol"
    menu = {"select": action, "wait": "Wait for evidence if no unique match is present"}
    answer = decider.choose(instruction + "\n" + context, menu)
    return dict(
        menu=menu,
        selection=answer.choice,
        review=answer.needs_review,
        confidence=answer.confidence,
        route=answer.route,
        sonic_ms=round(answer.latency_ms, 2),
    )


def _chip(image, box, *, inset=False):
    x, y, r, b = box
    if inset:
        # Ignore pointer highlights on the border of the control.
        dx, dy = (r - x) // 5, (b - y) // 5
        x, y, r, b = x + dx, y + dy, r - dx, b - dy
    return cv.resize(image[y:b, x:r], (32, 32), interpolation=cv.INTER_AREA)


def _difference(a, b):
    return cv.norm(a, b, cv.NORM_L1) / (255 * a.size)


def _similarity(a, b):
    return cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED).item()


def _same_site(a, b):
    return all(
        min(a[i + 2], b[i + 2]) - max(a[i], b[i]) >= 0.75 * max(a[i + 2] - a[i], b[i + 2] - b[i]) for i in (0, 1)
    )


class _ConsumedReference:
    """A sent control remains consumed until a distinct visual occurrence."""

    def __init__(self, image, state, hit):
        self.source = state["stream"], state["epoch"], image.shape
        self.seq, self.ms = state["seq"], state["ms"]
        self.sent_seq = self.seq
        self.box, self.ref = hit["box"], hit["reference"]
        self.control = _chip(image, self.box, inset=True)
        self.mark = _chip(image, self.ref)
        self.interrupt()
        self.present = True

    def interrupt(self):
        self.present = False
        self.away = None
        self.departure = self.returned = None

    def transition(self, image, state, hit):
        seq, ms = state["seq"], state["ms"]
        continuous = seq == self.seq + 1 and 0 < ms - self.ms <= 250
        self.seq, self.ms = seq, ms
        if not continuous or self.source != (state["stream"], state["epoch"], image.shape):
            self.interrupt()
            return None

        patch = _chip(image, self.ref)
        similarity = _similarity(patch, self.mark)
        if hit and not _same_site(hit["box"], self.box):
            self.interrupt()
            # Moving the buttons or the same reference is not a new input.
            if similarity < 0.8 and _similarity(_chip(image, hit["reference"]), self.mark) < 0.8:
                return dict(kind="changed_reference", previous_seq=self.sent_seq)
            return None

        # Loss of the whole view, a missing control or a relocated target
        # breaks the proof. A failed matcher alone never proves departure.
        anchored = any(
            _same_site(o["box"], self.box) and o.get("status") not in ("missing", "ambiguous", "reappeared")
            for o in state["regions"]
        )
        anchor = _chip(image, self.box, inset=True)
        if not anchored or _difference(anchor, self.control) > 0.05 or _similarity(anchor, self.control) < 0.90:
            self.interrupt()
            return None
        if not hit:
            if (
                not self.present
                or self.returned is not None
                or abs(similarity) >= 0.45
                or _difference(patch, self.mark) < 0.06
            ):
                self.interrupt()
            elif self.away is None:
                self.away, self.departure = patch, seq
            elif _difference(self.away, patch) > 0.05:
                self.interrupt()
            return None
        if not _same_site(hit["reference"], self.ref) or similarity < 0.85:
            self.interrupt()
            return None
        if self.departure is None or seq - self.departure < 2:
            self.interrupt()
            self.present = True
            return None
        if self.returned is None:
            self.returned = seq
            return None
        return dict(
            kind="returned_reference",
            previous_seq=self.sent_seq,
            departure_seq=self.departure,
            return_seq=self.returned,
        )


class Associations:
    def __init__(self, plan, log):
        self.plan = plan
        self.log = log
        self.memory = Memory()
        self.learning = False
        self.stage = None
        self.pending = None
        self.handled = set()
        self.previous = None
        self.candidate = None
        self.last_observation = None
        self.last_gate = None

    def _gate(self, state, reason, record=None):
        """Log only a transition. Never serialize a query, option, ID or location."""
        record = record or {}
        key = (reason, record.get("query"))
        if self.last_gate == key:
            return
        self.last_gate = key
        options = record.get("options", ())
        repeated = 0
        for field in options:
            if len({s.get("seq") for s in field.get("sources", ())}) > 1:
                repeated += 1
        self.log(
            event="association_gate",
            seq=state.get("seq"),
            reason=reason,
            unstable=sum(bool(o["text"]) and not o["stable"] for o in options),
            multiple_publications=repeated,
        )

    def _snapshot(self, state):
        return dict(seq=state["seq"], epoch=state["epoch"], version=self.memory.version, revision=self.memory.revision)

    def interrupt(self, state, event):
        if self.stage == "match" and not state.get("reset"):
            self.memory.observe(state)
            affected = self.memory.interrupt(event)
            if affected:
                self.log(event="relation_gap", uid=event["utterance_id"], subjects=affected, **self._snapshot(state))

    def _speech(self, state, speech, workers):
        m = self.memory
        m.observe(state)
        if self.pending:
            job, version, sentence, subjects = self.pending
            if not job.done():
                return
            self.pending = None
            result = job.result()
            changed = m.apply(version, sentence, subjects, result)
            self.log(
                event="relation_update",
                uid=sentence.id,
                subjects=subjects,
                amendment=result,
                applied=changed,
                **self._snapshot(state),
            )
        if not m.original:
            return
        for sentence in speech.sentences:
            if not sentence.final or sentence.id in self.handled:
                continue
            subjects = m.subjects(sentence)
            if not subjects and state["ms"] - sentence.end_ms < 1000:
                continue
            self.handled.add(sentence.id)
            if subjects:
                self.pending = workers.submit(interpret, sentence.text, subjects), m.version, sentence, subjects
                return

    def _match(self, image, state):
        self.candidate = None
        expiry = state.get("expires_ms", state.get("ms"))
        if (
            state.get("reset")
            or state.get("phase") == "baseline"
            or not state.get("stream")
            or type(state.get("epoch")) is not int
            or type(state.get("seq")) is not int
            or type(state.get("ms")) not in (float, int)
            or type(expiry) not in (float, int)
            or not isfinite(expiry)
            or not 0 <= state["ms"] <= expiry
        ):
            if self.previous:
                self.previous.interrupt()
            return None
        hit = counterpart(image, state)
        transition = self.previous.transition(image, state, hit) if self.previous else None
        if not hit or (self.previous and not transition):
            return None
        offer = dict(source="symbol", **hit)
        if transition:
            offer["transition"] = transition
        self.candidate = offer, _ConsumedReference(image, state, hit)
        return offer

    def observe(self, image, state, speech, workers):
        from freefall.perception.records import analyze_records

        if state.get("reset"):
            self.memory.clear()
            self.last_gate = None
            self.learning = False
            self.candidate = None
            if self.previous:
                self.previous.interrupt()
            self.last_observation = None
            self.stage = None
            return None
        text = [o["text"] for o in state["objects"] if o.get("text")]
        matching = self.plan["match"] and any(re.search(r"\bmatch(?:ing|es)?\b", s, re.I) for s in text)
        if matching and not speech.ready and any(re.search(r"\b(?:listen|hear)\b", s, re.I) for s in text):
            hit = self.memory.sample_speaker(image, state["ms"])
            if hit:
                self.log(event="speaking_view", seq=state["seq"], observation=hit)
        self._speech(state, speech, workers)
        if matching:
            self.last_gate = None
            self.learning = False
            self.last_observation = None
            self.stage = "match"
            return self._match(image, state)
        self.candidate = None
        if len(text) < 2:
            self._gate(state, "insufficient_text")
            return None
        result = analyze_records(image, state)
        kind = result["kind"]
        self.stage = kind
        if kind == "unknown" or result["ambiguous"] or not result["stable"]:
            reason = result.get("reason", "layout_unresolved")
            if kind == "options" and not result["stable"]:
                option = next((o for o in result["options"] if o["text"] and not o["stable"]), None)
                if not (result.get("query_field") or {}).get("stable"):
                    reason = "query_unstable"
                elif not option or option.get("id") is None:
                    reason = "option_unbound"
                else:
                    obj = next((o for o in state["objects"] if o.get("id") == option["id"]), {})
                    reason = "option_moved" if obj.get("status") == "moved" else "option_unstable"
            elif kind == "records" and not result["stable"]:
                reason = "records_unstable"
            self._gate(state, reason, result)
            return None
        if kind == "records":
            self.last_gate = None
            self.previous = None
            if not result.get("complete"):
                self.last_observation = None
                return None
            rows = result["records"]
            fingerprint = tuple(sorted((terms(r["key"]), terms(r["value"])) for r in rows))
            # Ticks between text publications may reuse exactly the same OCR
            # evidence. Require a separate reading for each field.
            stamps = [
                max((s["seq"] for s in field["sources"] if type(s["seq"]) is int), default=-1)
                for row in rows
                for field in row["fields"]
            ]
            old = self.last_observation
            if not old or old[0] != fingerprint or state["ms"] - old[2] > 3000:
                self.last_observation = fingerprint, max(stamps), state["ms"]
                return None
            if min(stamps) > old[1] and not self.learning:
                self.memory.clear()
                if self.memory.learn(rows, state["ms"], image=image):
                    self.learning = True
                    self.log(
                        event="learn",
                        facts=self.memory.original,
                        exemplars=len(self.memory.icons),
                        **self._snapshot(state),
                    )
            return None
        if kind != "options":
            return None
        self.previous = None
        self.learning = False
        self.last_observation = None
        if self.pending or not speech.ready:
            self._gate(state, "await_amendment" if self.pending else "await_speech", result)
            return None
        if result.get("complete") is not True:
            self._gate(state, "incomplete_options", result)
            return None
        proposal = self.memory.query(result, image=image, objects=state["objects"])
        if proposal:
            self._gate(state, "offered", result)
            return dict(source="association", epoch=state["epoch"], speech_revision=speech.revision, **proposal)
        key = terms(result.get("query") or "")
        if key in self.memory.answered:
            reason = "already_answered"
        elif key not in self.memory.current:
            reason = "unknown_key"
        elif not self.memory.current[key]:
            reason = "unresolved_value"
        else:
            reason = "unverified_option"
        self._gate(state, reason, result)

    def receipt(self, offer):
        if offer["source"] == "symbol":
            if self.candidate and self.candidate[0] == offer:
                self.previous = self.candidate[1]
                self.candidate = None
        else:
            self.memory.answered.add(offer["key"])
