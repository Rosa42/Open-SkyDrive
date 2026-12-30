"""One immediate response to a live, observed contact with an individually labeled control."""

from __future__ import annotations

from collections import Counter
from math import ceil
import re

import cv2 as cv
import numpy as np

from freefall.perception.controls import _area, _intersection, _iou
from freefall.perception.crossings import CrossingStream
from freefall.perception.repeated_controls import measure

if __package__:
    from .contact_forecast import ContactForecast
else:
    from contact_forecast import ContactForecast


def _refit(image, region, occupied=()):
    """Re-fit blank margins only. Never classify a glyph or enlarge a control."""
    labels = region["label_boxes"]
    if len(labels) != 1:
        return None
    surface = region["surface"]
    full = region.get("box")
    glyph = labels[0]
    if any(_intersection(o, surface) or _intersection(o, glyph) for o in occupied):
        return None
    if not full or _intersection(glyph, full) != _area(glyph):
        return None
    l, t, r, b = glyph
    if not 0 <= l < r <= image.shape[1] or not 0 <= t < b <= image.shape[0]:
        return None
    x, y, u, v = max(l, surface[0]), max(t, surface[1]), min(r, surface[2]), min(b, surface[3])
    if min(u - x, v - y) < 6 or [x, y, u, v] == list(glyph):
        return None
    if _iou([x, y, u, v], glyph) < 0.40:
        return None
    crop = image[t:b, l:r]
    trim = image[y:v, x:u]
    if max(cv.meanStdDev(trim)[1].ravel()) < 8:
        return None
    bg = np.median(np.vstack([crop[0], crop[-1], crop[:, 0], crop[:, -1]]), axis=0)
    residual = np.abs(crop.astype(np.float32) - bg).max(axis=2).astype(np.uint8)
    _, mask = cv.threshold(residual, 0, 255, cv.THRESH_BINARY | cv.THRESH_OTSU)
    if cv.connectedComponents(mask)[0] != 2:
        return None
    inner_res = residual[y - t : v - t, x - l : u - l]
    observed_bg = max(inner_res[0].max(), inner_res[-1].max(), inner_res[:, 0].max(), inner_res[:, -1].max())
    out = residual.copy()
    out[y - t : v - t, x - l : u - l] = 0
    if out.max() > observed_bg:
        return None
    inner = mask[y - t : v - t, x - l : u - l]
    if cv.countNonZero(inner[1:-1, 1:-1]) != cv.countNonZero(mask):
        return None
    return [x, y, u, v]


def _padding(boxes):
    """Match ScreenOCR.recognize's width ordering, two views per box and eight views per batch."""
    order = sorted((min(2048, ceil(48 * (r - x) / (b - y))), i) for i, (x, y, r, b) in enumerate(boxes))
    widths = [0] * len(order)
    for start in range(0, len(order), 4):
        group = order[start : start + 4]
        padded = max(64, ceil(group[-1][0] / 32) * 32)
        for _, i in group:
            widths[i] = padded
    return widths


def _extras(image, regions, outside, rows, boxes):
    """At most one additional pair, in an existing batch with identical padded widths."""
    if len(boxes) % 4 == 0:
        return []
    original = _padding(boxes)
    occupied = [row["box"] for row in rows]
    for region in outside:
        glyph = region["label_boxes"][0]
        if any(other is not region and _intersection(glyph, other["surface"]) for other in regions):
            continue
        clipped = _refit(image, region, occupied)
        if not clipped or any(_intersection(clipped, b) for b in boxes):
            continue
        if _padding([*boxes, clipped])[: len(boxes)] != original:
            continue
        return [clipped]
    return []


def _views(image, box):
    x, y, r, b = box
    patch = image[y:b, x:r]
    gray = cv.cvtColor(patch, cv.COLOR_BGR2GRAY)
    if cv.mean(gray)[0] < 128:
        gray = cv.bitwise_not(gray)
    normal = cv.normalize(gray, None, 0, 255, cv.NORM_MINMAX)
    return patch, cv.cvtColor(normal, cv.COLOR_GRAY2BGR)


def reread(image, rows, engine):
    """Read one isolated mark per measured strip, retaining the original OCR evidence."""
    boxes, outside = [], []
    regions = measure(image)
    for region in regions:
        if len(region["label_boxes"]) != 1:
            continue
        x, y, r, b = region["label_boxes"][0]
        l, t, u, v = region["surface"]
        if not (l <= x < r <= u and t <= y < b <= v):
            outside.append(region)
            continue
        if min(r - x, b - y) < 6:
            continue
        if any(min(u, q) > max(l, a) and min(v, s) > max(t, d) for a, d, q, s in (row["box"] for row in rows)):
            continue
        patch = image[y:b, x:r]
        if max(cv.meanStdDev(patch)[1].ravel()) < 8:
            continue
        boxes.append([x, y, r, b])
        if len(boxes) > 32:
            return rows
    if not boxes:
        return rows
    if outside:
        boxes.extend(_extras(image, regions, outside, rows, boxes))
    crops = [view for box in boxes for view in _views(image, box)]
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
        self.checks = Counter()
        self.forecast = ContactForecast()

    def active(self, state):
        return self._phase(state) == "phase_allowed"

    def _phase(self, state):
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
            # An isolated status word may belong to a preview of a later
            # turn. Wait for a fresh reading without competing future text.
            if self.alternating and re.search(r"\b(?:next|upcoming|soon|later|afterwards|tomorrow)\b", text):
                return "phase_veto"
            if re.fullmatch(
                r"(?:stop|wait|listen|pause[d]?|countdown|preview|replay|echo|end|.+['’]s turn)[.!]?", text
            ):
                return "phase_veto"
            allowed |= bool(re.fullmatch(r"(?:your turn|go|active|play(?:ing)?)(?: now)?[.!]?", text))
        return "phase_allowed" if allowed else "phase_unknown"

    def _count(self, reason):
        """Batch observation outcomes only. No target values or trajectories."""
        self.counts[reason] += 1
        if self.counts.total() == 256:
            self._emit_counts()

    def _emit_counts(self):
        if self.counts:
            extra = {"checks": dict(sorted(self.checks.items()))} if self.checks else {}
            self.log(event="contact_counts", counts=dict(self.counts), **extra)
            self.counts.clear()
            self.checks.clear()

    def flush(self):
        """Include the final partial batch. Forecast data is aggregate only."""
        self._emit_counts()
        if self.forecast is not None and self.forecast.totals["frames"]:
            self.log(event="contact_forecast", **self.forecast.finish())
            self.forecast = ContactForecast()

    def propose(self, image, state, clock):
        if not self.enabled and not self.observe_only:
            return None
        data = self.stream.feed(image, state)
        # Share the post-feed clock sample. An empty transition list does
        # not mean there was no update to the motion prediction.
        available = clock()
        if self.forecast is not None:
            try:
                self.forecast.observe(data, state, available)
            except Exception:
                # Discard partial counts and do not retry an unhealthy observer.
                self.forecast = None
                self.log(event="contact_forecast_fault", seq=state["seq"])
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
        if not state["ms"] <= available <= state["expires_ms"]:
            self._count("expired")
            return None
        # Count frame-level phase checks separately from event-level reasons.
        phase = self._phase(state)
        self.checks[phase] += 1
        if phase != "phase_allowed":
            for event in data["events"]:
                self.checks["blocked_arrival" if event.get("kind") == "arrived" else "blocked_other"] += 1
            self._count("turn_unconfirmed")
            return None
        arrivals = []
        for event in data["events"]:
            if event["kind"] != "arrived":
                kind = event["kind"]
                self.checks[kind if kind in ("approaching", "departed") else "other"] += 1
                continue
            self.checks["arrived"] += 1
            if event["confidence"] < 0.45:
                self.checks["weak"] += 1
                continue
            if event["overlap"] <= 0:
                self.checks["no_overlap"] += 1
                continue
            if not re.fullmatch("[a-zA-Z0-9]", event["text"]):
                self.checks["invalid_label"] += 1
                continue
            sites = [s for s in data["targets"] if s["text"].casefold() == event["text"].casefold()]
            if len(sites) != 1:
                self.checks["nonunique_label"] += 1
                continue
            if sites[0]["source"] != "outline":
                self.checks["no_outline"] += 1
                continue
            if sites[0]["id"] != event["target_id"]:
                self.checks["wrong_target"] += 1
                continue
            if (state["epoch"], event["track_id"]) in self.sent:
                self.checks["duplicate"] += 1
                continue
            self.checks["verified"] += 1
            arrivals.append(event)
        self.log(event="contacts", seq=state["seq"], targets=len(data["targets"]), arrivals=len(arrivals))
        if len(arrivals) != 1:
            self._count("ambiguous" if arrivals else "unconfirmed")
            return None
        self._count("proposed")
        hit = arrivals[0]
        return dict(identity=(state["epoch"], hit["track_id"]), value=hit["text"].lower(), box=hit["target_box"])
