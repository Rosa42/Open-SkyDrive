"""Compose visible relationships, amendments and click proposals in one session."""

from __future__ import annotations

import re
from dataclasses import dataclass
from math import isfinite

import cv2 as cv
from freefall.perception.visual_pairs import visual_pairs

if __package__:
    from .action_trace import association_scope
    from .relation_memory import Memory, _examples, terms, interpret
else:
    from action_trace import association_scope
    from relation_memory import Memory, _examples, terms, interpret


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


@dataclass(frozen=True)
class _Table:
    source: tuple
    stamp: tuple
    complete: bool
    rows: tuple
    markers: frozenset

    def repeats(self, old):
        return (
            old is not None
            and self.source == old.source
            and self.stamp[0] > old.stamp[0]
            and 0 < self.stamp[1] - old.stamp[1] <= 3000
            and len(self.rows) == len(old.rows)
            and all(a == b and _same_site(p, q) for (a, p), (b, q) in zip(self.rows, old.rows))
        )


def _table(state, result):
    """One current publication. Outside captions are learned from the page, never prescribed."""
    rows = result["records"]
    source = result.get("source") or {}
    if (
        len(rows) < 2 or not state.get("stream") or state.get("phase") == "baseline"
        or result.get("query") or result.get("query_field") or result.get("options")
        or any(source.get(k) != state.get(k) for k in ("stream", "epoch", "seq", "ms"))
        or not state["ms"] <= state.get("expires_ms", state["ms"])
    ):
        return None
    stamps = set()
    sites = []
    for row in rows:
        fields = row["fields"]
        if not row["stable"] or len(fields) < 2:
            return None
        for field in fields:
            refs = field["sources"]
            if not refs or not field["stable"] or field.get("ambiguous"):
                return None
            if any(type(r.get("seq")) is not int or type(r.get("ms")) not in (int, float) for r in refs):
                return None
            stamps.add(max((r["seq"], r["ms"]) for r in refs))
        sites.append(((terms(row["key"]), terms(row["value"])), tuple(row["box"])))
    keys, values = zip(*(pair for pair, _ in sites))
    if len(stamps) != 1 or not all(keys + values) or len(set(keys)) != len(keys) or set(keys).intersection(values):
        return None
    seq, ms = stamps.pop()
    if not 0 <= seq < state["seq"] or not 0 <= ms <= state["ms"] <= ms + 1200:
        return None
    x, y, r, b = zip(*(site for _, site in sites))
    markers = set()
    for obj in state["objects"]:
        text = obj.get("text")
        if (
            not text or obj.get("status") not in ("tracked", "observed") or obj.get("since", seq + 1) > seq
            or obj.get("evidence") != {"text": {"seq": seq, "ms": ms}} or not any(c.isalnum() for c in text)
        ):
            continue
        l, t, u, v = obj["box"]
        side = (u <= min(x), v <= min(y), l >= max(r), t >= max(b))
        if any(side):
            markers.add((text.strip().casefold(), side))
    return _Table((state["stream"], state["epoch"], result["axis"]), (seq, ms), result["complete"],
                  tuple(sorted(sites)), frozenset(markers))


@dataclass
class _FreshReads:
    """Two serial uncached reads, scoped to one post-gap epoch and speech revision."""

    source: tuple
    voice: tuple
    until: float
    expected: tuple | None = None
    first: tuple | None = None
    ready: tuple | None = None

    def valid(self, state, speech):
        return (
            self.source == (state.get("stream"), state["epoch"])
            and self.voice == (speech.revision, speech.discontinuities)
            and speech.ready and not state.get("reset") and state.get("phase") != "baseline"
            and state["ms"] <= self.until
        )


def _direct_table(image, state, sample, accepted, rows):
    """Use only live receipts for this capture. A conflicting visible label vetoes the read."""
    from freefall.perception.records import analyze_records

    if not rows or len(accepted) != len(rows) or len({o["id"] for o in accepted}) != len(rows):
        return None
    stamp = dict(seq=sample.seq, ms=sample.ms)
    for obj in accepted:
        if obj.get("evidence") != {"text": stamp} or obj.get("status") not in ("observed", "tracked"):
            return None
        if sum(o["text"] == obj["text"] and _same_site(o["box"], obj["box"]) for o in rows) != 1:
            return None
    for row in [*rows, *(o for o in state["objects"] if o.get("text"))]:
        if sum(o["text"] == row["text"] and _same_site(o["box"], row["box"]) for o in accepted) != 1:
            return None
    view = dict(state, objects=accepted)
    result = analyze_records(image, view)
    if result["kind"] != "records" or result["ambiguous"] or not result["stable"] or not result["complete"]:
        return None
    table = _table(view, result)
    if not table or not table.markers or table.stamp != (sample.seq, sample.ms):
        return None
    icons = _examples(image, result["records"])
    if len(icons) != len(table.rows):
        return None
    return table, icons, view, result


class Associations:
    def __init__(self, plan, log, *, recover_observations=False):
        self.plan = plan
        self.recover_observations = recover_observations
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
        self.suspended = False
        self.markers = frozenset()
        self.offer = None
        self.source = None
        self._fresh = None

    def begin_fresh(self, state, speech):
        """The caller uses a new, empty Reader only when this sample is requested."""
        check = self._fresh
        if not check or check.expected or check.ready or not check.valid(state, speech):
            return False
        check.expected = state["seq"], state["ms"]
        return True

    def submit_fresh(self, image, state, speech, sample, accepted_text, rows):
        """Before observe: stage a receipt and request one early follow-up, never learn here."""
        from freefall.perception.visual_records import verify_icons

        check = self._fresh
        if not check or check.expected is None:
            return False
        if state.get("reset"):
            return False  # observe clears all evidence and decides whether to resample
        self._fresh = None
        if (
            not check.valid(state, speech) or (sample.stream, sample.epoch) != check.source
            or (sample.seq, sample.ms) != check.expected or not sample.ms < state["ms"] <= sample.ms + 1200
        ):
            return False
        direct = _direct_table(image, state, sample, accepted_text(sample), rows)
        if not direct:
            return False
        table, icons, view, result = direct
        check.expected = None
        if not check.first:
            check.first = table, icons
            self._fresh = check
            self.log(event="relation_resample", capture=sample.seq, **self._snapshot(state))
            return True
        previous, examples = check.first
        if not table.repeats(previous) or table.markers != previous.markers or examples.keys() != icons.keys():
            return False
        keys = sorted(icons)
        left, right = [examples[k] for k in keys], [icons[k] for k in keys]
        if not all(verify_icons(left, right, i, i) for i in range(len(keys))):
            return False
        check.ready = state, view, result
        self._fresh = check
        return False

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
        self._fresh = None
        self.offer = None
        if self.stage == "match" and not state.get("reset") and not self.suspended:
            self.memory.observe(state)
            affected = self.memory.interrupt(event)
            if affected:
                self.log(event="relation_gap", uid=event["utterance_id"], subjects=affected, **self._snapshot(state))

    def _speech(self, state, speech, workers):
        if self.suspended:
            return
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

    def _drop_work(self, speech):
        if self.pending:
            job, _, sentence, _ = self.pending
            self.pending = None
            self.handled.add(sentence.id)
            job.cancel()  # Running futures can finish, but no longer have a consumer.
        self.handled.update(s.id for s in speech.sentences)
        self.offer = None

    def _retire(self, state, speech):
        self._fresh = None
        had_facts = bool(self.memory.original)
        self._drop_work(speech)
        self.memory.clear()
        self.suspended = False
        self.learning = False
        if had_facts:
            self.log(event="relation_retire", **self._snapshot(state))

    def _study(self, image, state, speech, result):
        table = _table(state, result)
        old, self.last_observation = self.last_observation, table
        if not table:
            return
        if self.learning:
            observed = {pair for pair, _ in table.rows}
            if observed <= self.memory.original.items() and (not table.complete or len(observed) == len(self.memory.original)):
                return
        repeated = table.repeats(old)
        shared = table.markers & old.markers if repeated else frozenset()
        if not table.complete:
            # A partial list never creates facts. It can only revoke an older
            # set after two readings reproduce a previously learned context.
            if self.memory.original and shared & self.markers:
                self._retire(state, speech)
            return
        if self.memory.original and not self.suspended:
            # No queries between the first complete publication and relearning,
            # even when a second publication never arrives.
            self.suspended = True
            self.learning = False
            self.memory.current.clear()
            self._drop_work(speech)
            self.log(event="relation_suspend", **self._snapshot(state))
        if not repeated or not old.complete:
            return
        if self.markers and not shared & self.markers:
            return  # An unrelated multi-label choice surface is not a teaching page.
        self._retire(state, speech)
        if self.memory.learn(result["records"], state["ms"], image=image):
            self.learning = True
            self.markers = shared
            self.log(
                event="learn", facts=self.memory.original, exemplars=len(self.memory.icons), **self._snapshot(state)
            )

    def observe(self, image, state, speech, workers):
        from freefall.perception.records import analyze_records

        self.offer = None
        source = state.get("stream"), state["epoch"]
        changed = self.source is not None and self.source != source
        previous_source, check = self.source, self._fresh
        self.source = source
        if state.get("reset") or changed:
            # Carry only a deadline to look again, never the table, icons, or an earlier sample.
            prior = self.last_observation
            retry = (
                self.recover_observations and state.get("reset") == "time_gap" and changed
                and source[0] and previous_source[0] == source[0]
                and speech.ready and not self.pending and not self.suspended
                and type(getattr(speech, "revision", None)) is int
                and type(getattr(speech, "discontinuities", None)) is int
                and (
                    (self.learning and self.stage == "records" and prior and prior.complete
                     and self.markers & prior.markers and 0 < state["ms"] - prior.stamp[1] <= 1200
                     and not self.memory.revision and not self.memory.answered)
                    or (check and check.voice == (speech.revision, speech.discontinuities)
                        and state["ms"] < check.until)
                )
            )
            self._retire(state, speech)
            if retry:
                self._fresh = _FreshReads(source, (speech.revision, speech.discontinuities),
                                          check.until if check else state["ms"] + 3000)
            self.markers = frozenset()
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
        if check:
            if matching or not check.valid(state, speech) or self.memory.original or self.pending or self.suspended:
                self._fresh = None
            elif check.ready:
                self._fresh = None
                delivery, view, record = check.ready
                if delivery is state:
                    self.last_gate = self.previous = self.candidate = None
                    self.stage = "records"
                    self.last_observation = check.first[0]
                    self._study(image, view, speech, record)
                    if self.learning:
                        self.log(event="relation_reobserved", first=check.first[0].stamp[0],
                                 second=self.last_observation.stamp[0], **self._snapshot(state))
                    return None
        if matching and not self.suspended and not speech.ready and any(re.search(r"\b(?:listen|hear)\b", s, re.I) for s in text):
            hit = self.memory.sample_speaker(image, state["ms"])
            if hit:
                self.log(event="speaking_view", seq=state["seq"], observation=hit)
        # Classify the current view before consuming any asynchronous response.
        # An amendment from the preceding view must not win a race with a table.
        result = analyze_records(image, state) if not matching and len(text) >= 2 else None
        if not result or result["kind"] != "records" or result["ambiguous"] or not result["stable"]:
            self.last_observation = None
        if not result or result["kind"] != "records":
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
            self._study(image, state, speech, result)
            return None
        if kind != "options":
            return None
        self._fresh = None
        self.previous = None
        self.learning = False
        self.last_observation = None
        visible = {t.strip().casefold() for t in text}
        self.markers = frozenset(m for m in self.markers if m[0] not in visible)
        if self.suspended:
            self._gate(state, "await_learning", result)
            return None
        if self.pending or not speech.ready:
            self._gate(state, "await_amendment" if self.pending else "await_speech", result)
            return None
        if result.get("complete") is not True:
            self._gate(state, "incomplete_options", result)
            return None
        proposal = self.memory.query(result, image=image, objects=state["objects"])
        if proposal:
            self._gate(state, "offered", result)
            self.offer = dict(source="association", epoch=state["epoch"], speech_revision=speech.revision, **proposal)
            return self.offer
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
        elif self.offer == offer and not self.suspended and self.memory.version == offer["version"]:
            self.memory.answered.add(offer["key"])
            self.offer = None
