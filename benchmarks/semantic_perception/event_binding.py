"""Bind signal changes to live examples named by later, separate UI captions.

Option legends, event timing, class evidence and permission are independent.
Neither a numeric badge nor a timing cue alone proposes a keyboard action.
"""

from __future__ import annotations

from collections import deque
from numbers import Real
from time import perf_counter
import re

import cv2 as cv

from freefall.perception.visual_signals import VisualSignals

if __package__:
    from . import event_diagnostics
    from .motion_evidence import MotionEvidence
else:
    import event_diagnostics
    from motion_evidence import MotionEvidence

_QUOTE = r"""\s+(?:at|on|for|when)\s+["“‘']([^”’"']{1,48})[”’"']"""
_PRE = re.compile(r"\b(?:watch|prepare|wait|look)" + _QUOTE, re.I)
_ACT = re.compile(r"\b(?:press|tap|respond|act|click)" + _QUOTE, re.I)
_REPORT_WINDOW_MS = 1550
_REPORT_DOWNSAMPLE = 4


def extract(text, bindings):
    start = _PRE.findall(text)
    go = _ACT.findall(text)
    if len(start) != 1 or len(go) != 1 or go[0].casefold() == start[0].casefold():
        return None
    allowed = {}
    for b in bindings:
        key = b["key"]
        if (
            not b["heard"]
            and re.fullmatch(r"[\da-zA-Z]", key)
            and re.search(r"\b" + re.escape(key) + r"\b", b["meaning"], re.I)
        ):
            allowed[key.casefold()] = b["meaning"]
    if len(allowed) < 2:
        return None
    return dict(preparation=start[0], trigger=go[0], allowed=allowed)


def _overlap(box, container):
    x, y, r, b = box
    l, t, u, v = container
    return l <= (x + r) / 2 < u and t <= (y + b) / 2 < v


def _readings(objects):
    """Use individually located OCR lines, suppressing a repeated parent transcript."""
    for obj in objects:
        if obj.get("status") in ("missing", "disappeared", "lost"):
            continue
        children = [r for r in obj.get("text_rows", ()) if r.get("text") and r.get("box")]
        combined = " ".join(r["text"].strip() for r in children).casefold()
        lines = list(children)
        if obj.get("text") and obj["text"].strip().casefold() != combined:
            lines.append(obj)
        for row in lines:
            valid = obj.get("status") not in ("ambiguous", "reappeared") and 0.8 <= row.get("confidence", 1) <= 1
            yield row["box"], row["text"].casefold().strip() if valid else None


def legend(layout, objects, allowed):
    """Read on-control captions and keyboard glyphs; do not infer key order."""
    rows = {}
    readings = list(_readings(objects))
    for group in layout["groups"]:
        for i in group:
            control = layout["controls"][i]
            box = control["box"]
            inside = [(rect, value) for rect, value in readings if _overlap(rect, box)]
            text = {value for _, value in inside}
            if None in text:
                continue
            keys = text & allowed.keys()
            names = [s for s in text - keys if 2 <= len(s) <= 36 and any(c.isalpha() for c in s)]
            if len(keys) == 1 and len(names) == 1:
                key = next(iter(keys))
                # Two OCR interpretations of the same crop are not two pieces of evidence.
                badges = [rect for rect, value in inside if value == key]
                captions = [rect for rect, value in inside if value == names[0]]
                if any(not _overlap(a, b) and not _overlap(b, a) for a in badges for b in captions):
                    rows.setdefault(names[0], []).append((key, box))
    matches = {label: items[0] for label, items in rows.items() if len(items) == 1}
    if len({key for key, _ in matches.values()}) != len(matches):
        return {}
    return matches


def _verified_group(layout, current, state, floor, floor_ms, allowed):
    """Independently ground a complete legend in this epoch's fresh readings."""
    if not current or not state.get("stream"):
        return None
    boxes = {tuple(box) for _, box in current.values()}
    groups = [
        group for group in layout["groups"]
        if len(group) == len(current) and {tuple(layout["controls"][i]["box"]) for i in group} == boxes
    ]
    if len(current) < 2 or len(groups) != 1:
        return ()
    fresh = []
    for obj in state["objects"]:
        stamps = obj.get("evidence", {})
        required = ["text"] if obj.get("text") else []
        if obj.get("text_rows"):
            required.append("moving_text")
        if required and all(
            isinstance(stamp := stamps.get(k), dict)
            and type(stamp.get("seq")) is int and type(stamp.get("ms")) in (int, float)
            and max(floor, obj.get("since", 0)) <= stamp["seq"] <= state["seq"]
            and floor_ms <= stamp["ms"] <= state["ms"] <= stamp["ms"] + 1200
            for k in required
        ):
            fresh.append(obj)
    if legend(dict(layout, groups=groups), fresh, allowed) != current:
        return ()
    return tuple(sorted((key, name, tuple(box)) for name, (key, box) in current.items()))


def reread(image, rows, allowed, engine):
    """Use sibling glyph sizes to ask OCR about a missing badge, never infer a key."""
    from freefall.perception.controls import analyze_controls

    layout = analyze_controls(image, [])
    candidates = []
    for group in layout["groups"]:
        anchors = []
        missing = []
        for i in group:
            box = layout["controls"][i]["box"]
            x, y, r, b = box
            inside = [row for row in rows if _overlap(row["box"], box)]
            keys = [row for row in inside if row["text"].casefold() in allowed]
            names = [row for row in inside if len(row["text"]) > 1]
            if len(keys) == 1:
                l, t, u, v = keys[0]["box"]
                anchors.append(((l - x) / (r - x), (t - y) / (b - y), (u - x) / (r - x), (v - y) / (b - y)))
            elif names and not keys:
                missing.append(box)
        if not anchors or not missing:
            continue
        if any(max(items) - min(items) > 0.12 for items in zip(*anchors)):
            continue
        l, t, u, v = (sum(items) / len(items) for items in zip(*anchors))
        for x, y, r, b in missing:
            rect = [
                max(x, round(x + (r - x) * l) - 2),
                max(y, round(y + (b - y) * t) - 2),
                min(r, round(x + (r - x) * u) + 2),
                min(b, round(y + (b - y) * v) + 2),
            ]
            a, m, c, n = rect
            if min(c - a, n - m) >= 5:
                candidates.append((rect, cv.resize(image[m:n, a:c], None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)))
    if candidates:
        batch = candidates[:10]
        for (box, _), (value, score) in zip(batch, engine.recognize([crop for _, crop in batch])):
            if score >= 0.9 and value.casefold() in allowed:
                rows.append(dict(box=box, text=value, confidence=score))
    return rows


def _feedback(obj, legend):
    text = obj.get("text", "").casefold().strip()
    if not text or len(text) > 60 or any(_overlap(obj["box"], box) for _, box in legend.values()):
        return None
    parts = " ".join(re.findall(r"\w+", text))
    # A live, composite status line referencing exactly one existing choice.
    # Do not use bare options, numeric statistics or a scene title as labels.
    if any(c.isdigit() for c in text) or not re.search(r"[·:—–-]", text):
        return None
    named = [label for label in legend if " " + label + " " in " " + parts + " "]
    return named[0] if len(named) == 1 else None


def choose(decider, plan, key, label):
    """Precompute a conditional decision; no observation is asserted in advance."""
    prompt = (
        plan["allowed"][key] + ". Conditional choice for a live '" + plan["trigger"] + "' signal. "
        "Only if the visual event matches a previously observed "
        + label
        + " and the labeled control still shows "
        + key
        + ", select the appropriate response."
    )
    menu = {
        "respond": "Press " + key + " for the verified " + label + " event",
        "wait": "Wait without pressing if the evidence is unclear",
    }
    result = decider.choose(prompt, menu)
    return dict(
        menu=menu,
        selection=result.choice,
        review=result.needs_review,
        confidence=result.confidence,
        route=result.route,
        sonic_ms=round(result.latency_ms, 2),
    )


class EventBinding:
    def __init__(self, plan, log):
        from freefall.perception.event_examples import EventExamples

        self.signals = VisualSignals(plan["trigger"], plan["preparation"])
        self.bank = EventExamples()
        self.regional = MotionEvidence()
        self.plan = plan
        self.log = log
        self.observing = True
        self.legend = {}
        self.layout = None
        self.expiry = 0
        self.pending = deque()
        self.previous = set()
        self.issued = set()
        self._surface = None
        self._floor = 0
        self._floor_ms = 0
        self._recheck = False
        self._delivery = None
        self._adjacent = None
        self._views = deque(maxlen=24)

    def submit_text(self, state, sample, accepted, rows):
        """Stage receipts for this tick's teaching only. The normal packet stays unchanged."""
        self._delivery = None
        if (
            not accepted
            or state.get("reset")
            or (sample.stream, sample.epoch) != (state.get("stream"), state["epoch"])
            or not self._floor <= sample.seq <= state["seq"]
            or not 0 <= state["ms"] - sample.ms <= _REPORT_WINDOW_MS
        ):
            self._adjacent = None
            return
        stamp = dict(seq=sample.seq, ms=sample.ms)
        if all(obj.get("evidence") == {"text": stamp} for obj in accepted):
            self._delivery = state, accepted, rows, sample
        else:
            self._adjacent = None

    def _new_status(self, box, end_seq, before=None):
        """A fresh read cannot make an old or interrupted status a new outcome."""
        views = [
            (seq, gray) for seq, gray, _, _ in self._views
            if seq >= end_seq - 1 and (before is None or seq < before)
        ]
        if len(views) < 2 or any(seq != end_seq - 1 + i for i, (seq, _) in enumerate(views)):
            return False
        x, y, r, b = (n // _REPORT_DOWNSAMPLE for n in box)
        crops = [gray[y:b, x:r] for _, gray in views]
        prior, initial = crops[:2]
        if min(initial.shape) < 3 or cv.meanStdDev(initial)[1].item() < 6:
            return False
        if cv.mean(cv.absdiff(prior, initial))[0] <= 10:
            return False
        return all(cv.norm(initial, current, cv.NORM_INF) <= 8 for current in crops[2:])

    def _paired_history(self, state, delivery, direct, previous):
        """Recover adjacent ended events only after the replacement has a live receipt.

        A delayed raw line alone is never a report. Bind its exact capture
        patch to an uninterrupted earlier interval and require a second OCR
        sample to prove the switch, at the same site, to a different label.
        """
        prior, self._adjacent = self._adjacent, None
        if len(self.pending) != 2:
            return False
        first, second = self.pending
        start, switch = first[2], second[2]
        if (
            first[0] == second[0] or first[0] in self.issued or second[0] in self.issued
            or switch - start < 2 or not 0 <= state["ms"] - first[1] <= _REPORT_WINDOW_MS
        ):
            return False
        history = [item for item in self._views if item[0] >= start - 1]
        if (
            len(history) != state["seq"] - start + 2 or not history[-1][3]
            or any(q != start - 1 + i or g != history[-1][3] for i, (q, _, _, g) in enumerate(history))
        ):
            return False
        if not delivery:
            self._adjacent = prior
            return False
        _, _, raw, sample = delivery
        if any(not row.get("text") or not row.get("box") or len(row["box"]) != 4 for row in raw):
            return False
        lines = [(name, row) for row in raw if (name := _feedback(row, self.legend))]
        if len(lines) != 1 or not start <= sample.seq <= state["seq"]:
            return False
        label, row = lines[0]
        box = tuple(row["box"])
        image = getattr(sample, "image", None)
        confidence = row.get("confidence")
        parts = re.split(r"\b" + re.escape(label) + r"\b", row["text"].casefold())
        # Both rows must use the same independently observed caption form.
        form = tuple(" ".join(p.split()) for p in parts)
        if (
            label in previous or len(form) != 2 or not any(c.isalpha() for c in "".join(form))
            or not isinstance(confidence, Real) or isinstance(confidence, bool) or not 0.9 <= confidence <= 1
            or image is None or image.shape != self._surface[-1]
            or any(other is not row and (
                _overlap(other["box"], box) or _overlap(box, other["box"])
            ) for other in raw)
        ):
            return False
        if direct and (
            len(direct) != 1 or direct[0][0] != label
            or tuple(direct[0][1]["box"]) != box or direct[0][1]["text"] != row["text"]
            or direct[0][1].get("since", 0) > sample.seq
            or direct[0][1].get("status") in ("ambiguous", "reappeared", "missing", "lost", "disappeared")
        ):
            return False
        # Compare the original OCR sample to the stored capture, never to
        # the screen at delivery. Do not retain a full image while waiting.
        _, view, stamp, _ = history[sample.seq - start + 1]
        d = _REPORT_DOWNSAMPLE
        x, y, r, b = (int(n) // d for n in box)
        if stamp != sample.ms or not (0 <= x < r <= view.shape[1] and 0 <= y < b <= view.shape[0]):
            return False
        crop = cv.resize(image[d * y:d * b, d * x:d * r], (r - x, b - y), interpolation=cv.INTER_AREA)
        if cv.norm(cv.cvtColor(crop, cv.COLOR_BGR2GRAY), view[y:b, x:r], cv.NORM_INF) != 0:
            return False
        if sample.seq < switch:
            if prior is None and self._new_status(box, start, before=switch):
                self._adjacent = first, second, label, box, sample.seq, form
            return False
        if not prior or not direct or prior[:2] != (first, second) or state["seq"] <= switch:
            return False
        _, _, older, site, source, previous_form = prior
        if (
            older == label or previous_form != form or not (_overlap(box, site) and _overlap(site, box))
            or not self._new_status(box, switch)
        ):
            return False
        if self._store_example(state, first, older, source, False, paired=True):
            self._store_example(state, second, label, sample.seq, True, paired=True)
        return True

    def _teach(self, state):
        now = state["ms"]
        # An event which expired during OCR may still have competed for
        # the same report at capture. Retain it as a blocker for one window.
        while self.pending and now - self.pending[0][1] > 2 * _REPORT_WINDOW_MS:
            self.pending.popleft()
        reports = [(label, o) for o in state["objects"] if (label := _feedback(o, self.legend))]
        delivery, self._delivery = self._delivery, None
        direct = []
        if delivery and delivery[0] is state:
            direct = [(label, o) for o in delivery[1] if (label := _feedback(o, self.legend))]
        else:
            delivery = None
        previous, self.previous = self.previous, {label for label, _ in reports + direct}
        if reports:
            self._adjacent = None
        elif (self._adjacent or delivery) and self._paired_history(state, delivery, direct, previous):
            return
        if direct:
            # Conflicting raw interpretations can share a single track in
            # the direct evidence store. They must never break a tie.
            raw = [
                label
                for o in delivery[2]
                if o.get("text")
                and o.get("box") is not None
                and len(o["box"]) == 4
                and (label := _feedback(o, self.legend))
            ]
            if len(direct) != 1 or raw != [direct[0][0]] or len(self.previous) != 1:
                return
            if reports and any(reports[0][1].get(k) != direct[0][1].get(k) for k in ("id", "box", "text")):
                return
        immediate = bool(direct and not reports)
        if immediate:
            reports = direct
        if len(reports) != 1:
            return
        label, obj = reports[0]
        if label in previous or obj.get("status") in ("ambiguous", "reappeared", "missing", "lost", "disappeared"):
            return
        # Capture and delivery can straddle several cue transitions. A
        # pre-existing caption is never a label for a later disappearance.
        evidence = obj.get("evidence", {}).get("text", {})
        seq, stamp = evidence.get("seq"), evidence.get("ms")
        if type(seq) is not int or not obj.get("since", 0) <= seq <= state["seq"]:
            return
        if type(stamp) not in (int, float) or not 0 <= now - stamp <= _REPORT_WINDOW_MS:
            return
        eligible = [
            item for item in self.pending if item[2] <= seq and 0 <= stamp - item[1] <= _REPORT_WINDOW_MS
        ]
        if len(eligible) != 1:
            return
        _, end_ms, end_seq = eligible[0]
        if now - end_ms > _REPORT_WINDOW_MS:
            return
        if immediate and not self._new_status(obj["box"], end_seq):
            return
        self._store_example(state, eligible[0], label, seq, immediate)

    def _store_example(self, state, ended, label, seq, immediate, *, paired=False):
        ident, end_ms, end_seq = ended
        taught = ident not in self.issued and self.bank.teach(ident, label)
        if taught or (not immediate and not paired):
            self.pending.remove(ended)
        if taught:
            learned_motion = self.regional.teach(ident, label)
            self.log(
                event="event_example", seq=state["seq"], id=ident, label=label,
                end_seq=end_seq, report_seq=seq, delay_ms=round(state["ms"] - end_ms), on_delivery=immediate,
                learned_motion=learned_motion, paired_history=paired,
            )
        return taught

    def observe(self, image, state):
        from freefall.perception.controls import analyze_controls

        surface = (state.get("stream"), state["epoch"], image.shape)
        if state.get("reset") or surface != self._surface:
            self._surface = surface
            self._floor = state["seq"]
            self._floor_ms = state["ms"]
            self._recheck = state.get("reset") == "time_gap"
            self.legend = {}
            self.layout = None
            self.expiry = 0
            self.pending.clear()
            self.previous.clear()
            self.issued.clear()
            self._views.clear()
            self._delivery = None
            self._adjacent = None
        scale = 1 / _REPORT_DOWNSAMPLE
        small = cv.resize(image, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        now = state["ms"]
        # The baseline can precede the first fresh reading by several frames.
        # Do not let cached rectangles prove that a control has stayed put.
        fresh_text = self._recheck and any(o.get("text") or o.get("text_rows") for o in state["objects"])
        if self.layout is None or now >= self.expiry or fresh_text:
            # Multi-line captions turn a surface into a text region in the
            # general layout analyzer. Detect sibling outlines first, then
            # independently bind their current badge and caption readings.
            self.layout = analyze_controls(image, [])
            self.expiry = now + 980
        current = legend(self.layout, state["objects"], self.plan["allowed"])
        if current != self.legend:
            self.log(event="live_legend", seq=state["seq"], observed=current)
        self.legend = current
        if current or now - self._floor_ms > 1200:
            self._recheck = False
        if not current:
            self.expiry = min(self.expiry, now + 410)
        rows = self.signals.update(image, state)
        active = {}
        excluded = [o["box"] for o in state["objects"] if o.get("text")]
        excluded.extend(box for _, box in self.legend.values())
        for r in rows:
            if r["event"] != "continued":
                self.log(event="signal", signal=r)
            if r["event"] != "disappeared":
                excluded.append(r["anchor"])
            if r["phase"] != "trigger":
                continue
            if r["event"] == "disappeared":
                if r.get("reason") != "reset":
                    # Issued events also compete for a visible report. They
                    # cannot supply examples for a different unanswered cue.
                    self.pending.append((r["id"], now, state["seq"]))
            else:
                active[r["id"]] = r["anchor"]
        context = _verified_group(self.layout, current, state, self._floor, self._floor_ms, self.plan["allowed"])
        self._views.append((state["seq"], cv.cvtColor(small, cv.COLOR_BGR2GRAY), now, context))
        preparing = any(r["phase"] == "preparation" and r["event"] != "disappeared" for r in rows)
        regions = self.regional.update(image, state, active, excluded, context, preparing)
        hits = self.bank.update(
            image, ms=now, epoch=state["epoch"], seq=state["seq"], active=active, excluded=excluded,
            stream=state.get("stream"), reset=state.get("reset"), legend=context,
        )
        self._teach(state)
        candidates = []
        for ident, result in hits.items():
            label = result.get("label")
            # An independent trajectory vote may resolve weak appearance.
            # Never let it override a competing answer or choose among cues.
            if ident in regions and context and len(active) == 1 and not preparing:
                vote = regions[ident]
                if label and vote["label"] != label:
                    self.log(event="event_disagreement", seq=state["seq"], id=ident)
                    continue
                if not label and result.get("evidence", {}).get("reason") == "weak":
                    result = dict(vote, method="region_motion")
                    label = vote["label"]
            if ident not in active or ident in self.issued or label not in self.legend:
                continue
            key, _ = self.legend[label]
            candidates.append(dict(id=ident, key=key, label=label, proof=result))
        if candidates:
            self.log(event="event_candidates", seq=state["seq"], items=candidates)
        if active and self.observing:
            try:
                report = event_diagnostics.measure(
                    state, rows, hits, getattr(self.bank, "assignment", None), context, regions, candidates,
                    self.issued, perf_counter() * 1000,
                )
            except Exception:
                # Disable only the failed observer. Preserve the already grounded candidates.
                self.observing = False
                self.log(event="event_observation_fault", seq=state["seq"])
            else:
                self.log(**report)
        return candidates

    def receipt(self, ident):
        self.issued.add(ident)
        self.signals.consume(ident)
