"""Match equivalent visible objects, compare repeated controls to a reference.

Only a stable measured discrepancy and a matching instruction warrant action.
We never infer the result of a click, or the order of a control's values.
"""

from __future__ import annotations

import re

import cv2 as cv
import numpy as np

from freefall.perception.ghost_pairs import Measurements, ghost_pairs
from freefall.perception.palettes import PaletteStream

_NEG = re.compile(r"\b(?:cannot|never|not|avoid|don't|don’t|unless|until|before|if|after|only when|except)\b", re.I)


def extract(text):
    out = {}
    clauses = [s.strip() for s in re.split(r"[.!?;\n]", text) if not _NEG.search(s)]
    for name, rule in (
        ("drag", r"^(?:please\s+)?drag\b.+\b(?:to|into|onto)\b.*\b(?:match\w*|corresponding|identical)\b"),
        (
            "click",
            r"^(?:please\s+)?(?:click|tap)\b.+\bcycle\b.*\b(?:match\w*|same)\b.*\b(?:reference|example|sample|pattern)\b",
        ),
    ):
        rules = [s for s in clauses if re.search(rule, s, re.I)]
        if len(rules) == 1:
            out[name] = rules[0]
    return out or None


def _middle(box):
    x, y, r, b = box
    return [(x + r) // 2, (y + b) // 2]


def _tone(row):
    return tuple(int(c) for c in row["bgr"])


def _similar(a, b):
    return max(abs(x - y) for x, y in zip(a, b)) < 21


def choose(decider, instruction, item):
    op = item["op"]
    proposal = (
        "Move the matching object into the corresponding empty outline"
        if op == "drag"
        else "Click the differing control once, then check its new color"
    )
    menu = {op: proposal, "wait": "Leave unchanged if the comparison is inconclusive or already correct"}
    result = decider.choose(instruction + "\n" + item["reason"], menu)
    return dict(
        menu=menu,
        selection=result.choice,
        review=result.needs_review,
        confidence=result.confidence,
        route=result.route,
        sonic_ms=round(result.latency_ms, 2),
    )


class Analogies:
    def __init__(self, plan, log):
        self.plan = plan
        self.log = log
        self.stream = PaletteStream(max_gap_ms=250) if "click" in plan else None
        self.previous = set()
        self.consumed = set()
        self.tones = {}
        self.last = None
        self.last_event = None
        self.measurements = Measurements()
        self.idle = None

    @staticmethod
    def _sample(image):
        return cv.resize(image, (96, 60), interpolation=cv.INTER_AREA)

    def due(self, image, ms):
        """Skip only inactive probes. A skipped probe can never support dispatch."""
        if self.idle is None:
            return True
        last, shape, thumb = self.idle
        if shape != image.shape or not 0 < ms - last < 400:
            return True
        changed = np.max(cv.absdiff(thumb, self._sample(image)), axis=2) > 18
        return np.count_nonzero(changed) >= max(4, changed.size // 100)

    def wake(self):
        self.idle = None

    def measure(self, image):
        return ghost_pairs(image, cache=self.measurements) if "drag" in self.plan else None

    def observe(self, image, state, pairs, report=None):
        self.wake()
        epoch, seq = state["epoch"], state["seq"]
        continuity = self.last == (epoch, seq - 1) and not state.get("reset")
        self.last = (epoch, seq)
        offers = []
        now = set()
        if pairs and not pairs["ambiguous"] and not pairs["dropped"]:
            for row in pairs["matches"]:
                if row["reason"] != "reciprocal":
                    continue
                signature = (tuple(row["source"]), tuple(row["destination"]))
                now.add(signature)
                if continuity and signature in self.previous and signature not in self.consumed:
                    offers.append(
                        dict(
                            op="drag",
                            points=[_middle(b) for b in signature],
                            box=row["source"],
                            signature=signature,
                            confidence=row["score"],
                            reason="Unique reciprocal shape match. One solid source and a corresponding dashed empty outline are still visible.",
                        )
                    )
        self.previous = now
        if self.stream:
            if report is None:
                report = self.stream.feed(image, state["ms"])
            if report.get("ms") != state["ms"]:
                return None
            if report["status"] == "observed" and not report["reset"]:
                for row in report["comparisons"]:
                    if row["status"] != "mismatch" or row["stable_frames"] < 2:
                        continue
                    ref = tuple(row["reference_bgr"])
                    signature = tuple(row["box"])
                    prior = self.tones.get(signature, [])
                    if any(_similar(ref, r) and _similar(_tone(row), c) for r, c in prior):
                        continue
                    offers.append(
                        dict(
                            op="click",
                            points=[row["point"]],
                            box=row["box"],
                            confidence=row["confidence"],
                            reference=ref,
                            tone=_tone(row),
                            signature=signature,
                            reason="Two aligned arrays are visible. The measured control color differs from the corresponding example.",
                        )
                    )
        if (
            image is not None
            and not offers
            and not state.get("reset")
            and not (pairs and (pairs["matches"] or pairs["ambiguous"] or pairs["dropped"]))
            and not (report and (report.get("comparisons") or report.get("reset")))
        ):
            self.idle = state["ms"], image.shape, self._sample(image)
        if not offers or not continuity or state["phase"] == "baseline":
            return None
        if len({x["op"] for x in offers}) > 1:
            return None
        offer = max(offers, key=lambda x: x["confidence"])
        key = offer["op"], offer["signature"], offer.get("tone")
        if self.last_event != key:
            self.log(event="comparison", seq=seq, offer=offer)
            self.last_event = key
        return offer

    def receipt(self, item):
        if item["op"] == "drag":
            self.consumed.add(item["signature"])
        else:
            self.tones.setdefault(item["signature"], []).append((item["reference"], item["tone"]))
