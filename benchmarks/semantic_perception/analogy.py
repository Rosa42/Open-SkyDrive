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


def _same_site(a, b):
    """Allow detector jitter only to veto a repeat, never to grant an action."""
    x, y, r, d = a
    l, t, u, v = b
    common = max(0, min(r, u) - max(x, l)) * max(0, min(d, v) - max(y, t))
    return common >= 0.85 * max((r - x) * (d - y), (u - l) * (v - t))


def _same_reading(current, prior):
    if _similar(current, prior):
        return True
    # A common brightness change scales the reference and control together.
    scale = max(current) / max(1, max(prior))
    return _similar(current, tuple(scale * v for v in prior))


def _structure(image, box):
    """Local contrast pattern, independent of brightness and global background."""
    x, y, r, b = box
    patch = cv.resize(image[y:b, x:r], (12, 12), interpolation=cv.INTER_AREA).astype(np.float32)
    patch -= patch.mean(axis=(0, 1))
    return cv.normalize(patch, None).ravel(), float(patch.std())


def _surface_sites(matches, report, previous):
    """Use positive evidence of another kind of comparison, never mere absence."""
    if report and (report.get("reset") or report.get("status") == "ambiguous"):
        return None
    rows = report.get("comparisons") if report else None
    if matches and not rows:
        # An individual pair may disappear when placed. It does not end the layout.
        prior = previous[1] if previous and previous[0] == "drag" else None
        return "drag", prior if prior in matches else min(matches)
    if not rows or matches or report["status"] != "observed":
        return None
    if any(row["status"] not in ("match", "mismatch") for row in rows):
        return None
    members = (report.get("reference") or {}).get("members", ())
    sites = tuple(tuple(m["box"]) for m in members)
    if len(set(sites)) == len(rows) and len(sites) >= 2:
        return "click", sites
    return None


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
        self.generation = 0
        self._surface = self._probe = None

    def _observe_surface(self, image, state, pairs, matches, report, continuity):
        """Retire receipts only after a verified replacement of the comparison surface."""
        previous, self._probe = self._probe if continuity else None, None
        if (
            image is None
            or state.get("reset")
            or state["phase"] == "baseline"
            or (pairs and (pairs["dropped"] or pairs["ambiguous"]))
        ):
            return
        sites = _surface_sites(matches, report, previous)
        if not sites or sites[0] not in self.plan:
            return
        kind, boxes = sites
        if self._surface:
            old_kind, shape, prior_markers = self._surface
            if kind == old_kind or shape != image.shape:
                return
            # A second panel can coexist elsewhere. Its mere presence cannot
            # unlock a control if any old reference is still visibly in place.
            residual = max(abs(float(prior @ _structure(image, rect)[0])) for rect, prior in prior_markers)
            if residual >= 0.65:
                return
        signatures = [_structure(image, rect) for rect in boxes]
        if any(contrast < 8 for _, contrast in signatures):
            return
        markers = [(rect, pattern) for rect, (pattern, _) in zip(boxes, signatures)]
        self._probe = (kind, boxes, markers)
        if not previous or previous[:2] != sites:
            return
        agreement = min(float(a @ b) for (_, a), (_, b) in zip(previous[2], markers))
        if agreement < 0.8:
            return
        if self._surface:
            self.generation += 1
            self.log(
                event="comparison_surface",
                seq=state["seq"],
                generation=self.generation,
                previous=old_kind,
                current=kind,
                sites=boxes,
                previous_sites=[site for site, _ in prior_markers],
                old_max_similarity=round(residual, 4),
                new_min_similarity=round(agreement, 4),
                retired=len(self.consumed) + sum(map(len, self.tones.values())),
            )
            self.consumed.clear()
            self.tones.clear()
            self.last_event = None
        self._surface = (kind, image.shape, markers)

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

    def interrupt(self):
        """Retain sent receipts, discard unfinished measurements and stability."""
        self.wake()
        self.previous.clear()
        self.last = self._probe = None
        if self.stream:
            self.stream = PaletteStream(max_gap_ms=self.stream.max_gap_ms)

    def measure(self, image):
        return ghost_pairs(image, cache=self.measurements, matches_only=True) if "drag" in self.plan else None

    def observe(self, image, state, pairs, report=None):
        self.wake()
        epoch, seq = state["epoch"], state["seq"]
        continuity = self.last == (epoch, seq - 1) and not state.get("reset")
        self.last = (epoch, seq)
        offers = []
        matched = {}
        if self.stream:
            if report is None:
                report = self.stream.feed(image, state["ms"])
            if report.get("ms") != state["ms"]:
                self._probe = None
                self.previous.clear()
                return None
        if pairs and not pairs["ambiguous"] and not pairs["dropped"]:
            for row in pairs["matches"]:
                if row["reason"] != "reciprocal":
                    continue
                signature = (tuple(row["source"]), tuple(row["destination"]))
                matched[signature] = row
        now = set(matched)
        self._observe_surface(image, state, pairs, now, report, continuity)
        for signature, row in matched.items():
            if not continuity or signature not in self.previous:
                continue
            if any(_same_site(signature[0], a) and _same_site(signature[1], b) for a, b in self.consumed):
                continue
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
            if (
                report["status"] == "observed"
                and not report["reset"]
                and all(row["status"] in ("match", "mismatch") for row in report["comparisons"])
            ):
                for row in report["comparisons"]:
                    if row["status"] != "mismatch" or row["stable_frames"] < 2:
                        continue
                    ref = tuple(row["reference_bgr"])
                    signature = tuple(row["box"])
                    prior = (p for site, reads in self.tones.items() if _same_site(signature, site) for p in reads)
                    if any(_same_reading(ref + _tone(row), r + c) for r, c in prior):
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
        if self._surface and offer["op"] != self._surface[0]:
            return None
        offer["generation"] = self.generation
        key = offer["op"], offer["signature"], offer.get("tone")
        if self.last_event != key:
            self.log(event="comparison", seq=seq, offer=offer)
            self.last_event = key
        return offer

    def receipt(self, item):
        if item.get("generation", self.generation) != self.generation:
            return
        if item["op"] == "drag":
            self.consumed.add(item["signature"])
        else:
            self.tones.setdefault(item["signature"], []).append((item["reference"], item["tone"]))
