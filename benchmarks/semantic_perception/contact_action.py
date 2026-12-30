"""One immediate response to a live, observed contact with an individually labeled control."""

from __future__ import annotations

from collections import Counter
import re

import cv2 as cv

from freefall.perception.crossings import CrossingStream
from freefall.perception.repeated_controls import measure


def reread(image, rows, engine):
    """Read one isolated mark per measured strip, retaining the original OCR evidence."""
    crops, boxes = [], []
    for region in measure(image):
        if len(region["label_boxes"]) != 1:
            continue
        x, y, r, b = region["label_boxes"][0]
        l, t, u, v = region["surface"]
        if not (l <= x < r <= u and t <= y < b <= v) or min(r - x, b - y) < 6:
            continue
        if any(min(u, q) > max(l, a) and min(v, s) > max(t, d) for a, d, q, s in (row["box"] for row in rows)):
            continue
        patch = image[y:b, x:r]
        if max(cv.meanStdDev(patch)[1].ravel()) < 8:
            continue
        gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
        if cv.mean(gray)[0] < 128:
            gray = cv.bitwise_not(gray)
        normal = cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX)
        crops.extend([patch, cv.cvtColor(normal, cv.COLOR_GRAY2BGR)])
        boxes.append([x, y, r, b])
        if len(boxes) > 32:
            return rows
    if not boxes:
        return rows
    readings = engine.recognize(crops)
    result = list(rows)
    for box, (a, s), (b, t) in zip(boxes, readings[::2], readings[1::2], strict=True):
        if re.fullmatch("[a-zA-Z0-9]", a) and a.casefold() == b.casefold() and min(s, t) >= 0.9:
            result.append(dict(text=a, box=box, confidence=min(s, t)))
    return result


_ARRIVAL = re.compile(r"\b(?:reach\w*|arriv\w*|touch\w*|cross\w*|contact\w*)\b", re.I)
_DENIAL = re.compile(r"\b(?:no|not|avoid|never|don['’]t|cannot|can['’]t|forbidden|disabled)\b", re.I)
_PRESS = re.compile(
    r"\bpress\s+(?:\(?or\s+(?:click|tap)\)?\s+)?"
    r"(?:(?:a|an|the|its|this|that|matching|corresponding|indicated|shown|displayed|visible|keyboard)\s+){0,5}"
    r"(?:letter|key|number|digit)s?\b",
    re.I,
)
_POINTER = r"(?:mouse|pointer|finger|trackpad|touchpad|touchscreen)"


def requirement(text):
    """Bind one contact clause to an expressly permitted keyboard response."""
    rules = []
    for raw in re.split(r"[.!?\n]", text):
        line = raw.strip()
        if _DENIAL.search(line) and re.search(r"\b(?:press|keys?|keyboard)\b", line, re.I):
            return None
        if re.search(
            rf"\b(?:(?:{_POINTER}|click|tap)[ -]only|(?:only use|use only) (?:the |your |a )?{_POINTER})\b",
            line,
            re.I,
        ):
            return None
        actions = list(re.finditer(r"\b(?:press|tap|click)\b", line, re.I))
        if not _ARRIVAL.search(line) or not actions:
            continue
        press = _PRESS.search(line)
        if not press or len(actions) > 2 or sum(m[0].casefold() == "press" for m in actions) != 1:
            return None
        if re.search(r"\b(?:until|before|unless|except|if|hold|release|then)\b|;", line, re.I):
            return None
        # A pointer action is optional only when expressly offered as an
        # alternative. It cannot stand in for an instruction to press a key.
        if len(actions) == 2 and not re.search(r"\bor\s+$", line[: actions[1].start()], re.I):
            return None
        # An on-screen object in the condition is not the input device.
        response = re.split(r"\b(?:when|as|once|or\s+(?:click|tap))\b", line[press.end() :], maxsplit=1, flags=re.I)[0]
        if re.search(rf"\b{_POINTER}\b|\bon (?:the )?screen\b", response, re.I):
            return None
        if actions[0].start() == press.start() and re.search(
            rf"\b(?:with|use|using)\s+(?:(?:a|the|your)\s+)?{_POINTER}\b", line[: press.start()], re.I
        ):
            return None
        rules.append(line)
    return rules[0] if len(rules) == 1 else None


def decide(decider, clause):
    menu = {
        "respond": "Press the keyboard key matching the visible label once when contact is observed",
        "wait": "Wait without responding if the target is not uniquely identified",
    }
    result = decider.choose(
        "Conditional instruction: "
        + clause
        + " Only a verified arrival at a uniquely labeled visible target qualifies.",
        menu,
    )
    return dict(
        menu=menu,
        selection=result.choice,
        review=result.needs_review,
        confidence=result.confidence,
        route=result.route,
        sonic_ms=round(result.latency_ms, 2),
    )


class Contacts:
    def __init__(self, decision, log, instructions=""):
        approved = decision["selection"] == "respond" and not decision["review"]
        self.enabled = approved and requirement(instructions) is not None
        self.observe_only = approved and not instructions
        self.alternating = bool(re.search(r"\b(?:turns?|countdown|take turns|alternate)\b", instructions, re.I))
        self.stream = CrossingStream(max_gap_ms=250)
        self.log = log
        self.sent = set()
        self.counts = Counter()

    def active(self, state):
        allowed = not self.alternating
        for obj in state.get("objects", ()):
            ev = obj.get("evidence", {}).get("text", {})
            if (
                obj.get("status") not in ("observed", "tracked")
                or not 0 <= ev.get("seq", -1) <= state["seq"]
                or not 0 <= state["ms"] - ev.get("ms", -1000) <= 800
            ):
                continue
            text = (obj.get("text") or "").strip().casefold()
            if re.fullmatch(
                r"(?:stop|wait|listen|pause[d]?|countdown|preview|replay|echo|end|.+['’]s turn)[.!]?", text
            ):
                return False
            allowed |= bool(re.fullmatch(r"(?:your turn|go|active|play(?:ing)?)(?: now)?[.!]?", text))
        return allowed

    def _count(self, reason):
        """Batch observation outcomes only. No target values or trajectories."""
        self.counts[reason] += 1
        if self.counts.total() == 256:
            self.log(event="contact_counts", counts=dict(self.counts))
            self.counts.clear()

    def propose(self, image, state, clock):
        if not self.enabled and not self.observe_only:
            return None
        data = self.stream.feed(image, state)
        if data["reset"]:
            self._count("reset")
            return None
        if not data["events"]:
            if not data["targets"]:
                self._count("no_targets")
            elif not any(site["source"] == "outline" for site in data["targets"]):
                self._count("no_outline")
            else:
                self._count("no_transition" if data["tracks"] else "no_motion")
            return None
        if not self.enabled:
            return None
        if not state["ms"] <= clock() <= state["expires_ms"]:
            self._count("expired")
            return None
        if not self.active(state):
            self._count("turn_unconfirmed")
            return None
        arrivals = []
        for event in data["events"]:
            if (
                event["kind"] != "arrived"
                or event["confidence"] < 0.45
                or event["overlap"] <= 0
                or not re.fullmatch("[a-zA-Z0-9]", event["text"])
            ):
                continue
            sites = [s for s in data["targets"] if s["text"].casefold() == event["text"].casefold()]
            if len(sites) != 1 or sites[0]["source"] != "outline" or sites[0]["id"] != event["target_id"]:
                continue
            if (state["epoch"], event["track_id"]) not in self.sent:
                arrivals.append(event)
        self.log(event="contacts", seq=state["seq"], targets=len(data["targets"]), arrivals=len(arrivals))
        if len(arrivals) != 1:
            self._count("ambiguous" if arrivals else "unconfirmed")
            return None
        self._count("proposed")
        hit = arrivals[0]
        return dict(identity=(state["epoch"], hit["track_id"]), value=hit["text"].lower(), box=hit["target_box"])
