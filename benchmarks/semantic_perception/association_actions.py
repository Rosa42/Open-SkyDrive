"""Compose visible relationships, amendments and click proposals in one session."""

from __future__ import annotations

import re
from freefall.perception.visual_pairs import visual_pairs

if __package__:
    from .relation_memory import Memory, terms, interpret
else:
    from relation_memory import Memory, terms, interpret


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
        if offer.get("criterion") == "visual_and_text":
            context += (
                f"The visible label '{offer['observed_value']}' differs by one character. "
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
        self.offered = False
        self.vacant = 0
        self.last_observation = None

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
            self.log(event="relation_update", uid=sentence.id, subjects=subjects, amendment=result, applied=changed)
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
        hit = counterpart(image, state)
        if not hit:
            self.vacant += 1
            return None
        if self.previous is None or max(abs(x - y) for x, y in zip(self.previous, hit["box"])) > 12:
            self.previous = hit["box"]
            self.offered = False
        self.vacant = 0
        if self.offered:
            return None
        return dict(source="symbol", **hit)

    def observe(self, image, state, speech, workers):
        from freefall.perception.records import analyze_records

        if state.get("reset"):
            self.memory.clear()
            self.learning = False
            self.previous = None
            self.last_observation = None
            self.stage = None
            return None
        self._speech(state, speech, workers)
        text = [o["text"] for o in state["objects"] if o.get("text")]
        matching = self.plan["match"] and any(re.search(r"\bmatch(?:ing|es)?\b", s, re.I) for s in text)
        if matching:
            self.learning = False
            self.last_observation = None
            self.stage = "match"
            return self._match(image, state)
        if len(text) < 2:
            return None
        result = analyze_records(image, state)
        kind = result["kind"]
        self.stage = kind
        if kind == "unknown" or result["ambiguous"] or not result["stable"]:
            return None
        if kind == "records":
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
                        event="learn", seq=state["seq"], facts=self.memory.original, exemplars=len(self.memory.icons)
                    )
            return None
        if kind != "options":
            return None
        self.previous = None
        self.learning = False
        self.last_observation = None
        if self.pending or not speech.ready:
            return None
        proposal = self.memory.query(result, image=image, objects=state["objects"])
        if proposal:
            return dict(source="association", **proposal)

    def receipt(self, offer):
        if offer["source"] == "symbol":
            self.offered = True
        else:
            self.memory.answered.add(offer["key"])
