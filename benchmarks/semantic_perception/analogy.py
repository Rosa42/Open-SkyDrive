"""Match equivalent visible objects, compare repeated controls to a reference.

Only a stable measured discrepancy and a matching instruction warrant action.
Click selection never uses expected responses. A separate diagnostic compares
past responses with subsequent verified observations.
"""

from __future__ import annotations

import re
from time import perf_counter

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


def _clock():
    return perf_counter() * 1000


class _CycleEffect:
    """Observe selected offers and their existing verification. No decision callbacks."""

    def __init__(self):
        from freefall.perception.discrete_effect import DiscreteEffect

        self.memory = DiscreteEffect(radius=20)
        self.rows = self.anchor = self.offered = None

    def interrupt(self, reason):
        self.rows = self.anchor = self.offered = None
        self.memory.interrupt(reason)

    def frame(self, state, scope, rows, pending, layout):
        self.offered = None
        if not rows or len(rows) > 32 or layout and not pending:
            return self.interrupt("unresolved")
        if bool(pending) != bool(self.memory.pending):
            return self.interrupt("missing_receipt")
        if not self.memory.begin(scope, state["seq"], state["ms"], state["expires_ms"], _clock()):
            self.rows = self.anchor = None
            return
        if self.anchor is None:
            self.anchor = rows
        boxes = [b for r in rows for b in r[1:3]]
        if len(rows) != len(self.anchor) or any(
            a[0] < b[2] and b[0] < a[2] and a[1] < b[3] and b[1] < a[3] for i, a in enumerate(boxes) for b in boxes[:i]
        ):
            return self.interrupt("membership")
        for i, (a, b) in enumerate(zip(self.anchor, rows, strict=True)):
            if a[:2] != b[:2] or not _similar(a[4], b[4]):
                return self.interrupt("reference")
            if pending and i == pending[-1]:
                # The controller already checks transient enlargements. Keep
                # the exact centre and demand the exact original box at rest.
                if a[2] != b[2] and (
                    _same_site(a[2], b[2]) or any(a[2][k] + a[2][k + 2] != b[2][k] + b[2][k + 2] for k in (0, 1))
                ):
                    return self.interrupt("moved")
            elif a[2:4] != b[2:4] or not _similar(a[5], b[5]):
                return self.interrupt("peer")
        self.rows = rows

    def _member(self, item):
        box = tuple(item["signature"])
        if (
            self.rows
            and item["op"] == "click"
            and item["generation"] == self.memory.scope[2]
            and tuple(item["box"]) == box
            and item["points"] == [_middle(box)]
        ):
            for i, r in enumerate(self.rows):
                if r[2] == box and r[3] == "mismatch" and r[4:] == (item["reference"], item["tone"]):
                    return i
        return None

    def freeze(self, item):
        if self.rows and not self.memory.pending and (i := self._member(item)) is not None:
            self.memory.freeze(i, self.rows[i][5], _clock)
            # Identity only. The immutable feature copy lives in the meter.
            self.offered = item

    def accept(self, item, pending):
        scope, seq, _, rows, index = pending
        if (
            item is not self.offered
            or scope != self.memory.scope
            or self.rows != rows
            or self._member(item) != index
            or not self.memory.accept((seq, index), _clock())
        ):
            return self.interrupt("other_receipt")
        self.offered = None

    def verify(self, key, reason, current):
        i = key[1]
        if (
            reason != "isolated_change"
            or not current
            or not self.rows
            or current[3] != self.rows
            or self.rows[i][2] != self.anchor[i][2]
        ):
            return self.interrupt("unverified")
        row = self.rows[i]
        if not self.memory.verify(key, row[5], _clock()):
            return self.interrupt("not_verified")
        anchor = list(self.anchor)
        anchor[i] = (*row[:4], anchor[i][4], row[5])
        self.anchor = tuple(anchor)

    def finish(self):
        if self.memory.pending:
            self.interrupt("censored")
        return self.memory.summary()


class CycleFeedback:
    """Post-dispatch telemetry only. Nothing here grants a click or clears a receipt."""

    def __init__(self, log):
        self.log = log
        self.current = self.pending = None
        try:
            self.effect = _CycleEffect()
        except Exception:
            self.effect = None

    def _effect(self, operation, *args):
        if self.effect is not None:
            try:
                return getattr(self.effect, operation)(*args)
            except Exception:
                # The optional observer has no veto over a foreground action.
                self.effect = None

    @staticmethod
    def _rows(report):
        refs = (report.get("reference") or {}).get("members", ())
        controls = (report.get("candidate") or {}).get("members", ())
        rows = report["comparisons"]
        if not len(refs) == len(controls) == len(rows) or len(rows) < 2:
            return None
        sites = []
        for i, row in enumerate(rows):
            j = row["candidate_index"]
            if (
                row["index"] != i
                or not 0 <= j < len(rows)
                or row["status"] not in ("match", "mismatch")
                or tuple(row["box"]) != tuple(controls[j]["box"])
                or tuple(row["reference_bgr"]) != _tone(refs[i])
                or _tone(row) != _tone(controls[j])
            ):
                return None
            sites.append((j, tuple(refs[i]["box"]), tuple(row["box"]), row["status"], _tone(refs[i]), _tone(row)))
        return tuple(sites) if len({s[0] for s in sites}) == len(rows) else None

    def receipt(self, item):
        if not self.current or self.pending or item.get("op") != "click":
            self._effect("interrupt", "other_receipt")
            return
        scope, seq, ms, rows = self.current
        indices = [i for i, r in enumerate(rows) if r[2] == tuple(item["signature"]) and r[3] == "mismatch"]
        if len(indices) != 1 or scope[2] != item["generation"] or item["points"] != [_middle(item["signature"])]:
            self._effect("interrupt", "other_receipt")
            return
        self.pending = scope, seq, ms, rows, indices[0]
        self._effect("accept", item, self.pending)
        self.last = seq, ms
        self.changed = None
        self.settled = self.pulses = 0
        self.expanded = False

    def _finish(self, state, reason, outcome="unverified"):
        _, source, ms, _, target = self.pending
        self.pending = None
        self.log(
            event="cycle_feedback",
            source=source,
            seq=state["seq"],
            elapsed_ms=round(state["ms"] - ms, 1),
            outcome=outcome,
            reason=reason,
            layout_resets=self.pulses,
        )
        self._effect("verify", (source, target), reason, self.current)

    def observe(self, state, report, pairs, generation):
        self.current = None
        if not self.pending and (not report or report.get("stable_frames", 0) < 2):
            self._effect("interrupt", "unstable")
            return
        scope = state.get("stream"), state["epoch"], generation
        n, now = state["seq"], state["ms"]
        valid = (
            scope[0]
            and not state.get("reset")
            and state["phase"] != "baseline"
            and report
            and report["ms"] == now
            and report["status"] == "observed"
            and report.get("reset") in (None, False, "layout")
            and not (pairs and (pairs["matches"] or pairs["ambiguous"] or pairs["dropped"]))
        )
        rows = self._rows(report) if valid else None
        self._effect("frame", state, scope, rows, self.pending, report and report.get("reset"))
        if rows and not report.get("reset") and report["stable_frames"] >= 2:
            self.current = scope, n, now, rows
        if not self.pending:
            return
        original, _, start, prior, target = self.pending
        seq, ms = self.last
        self.last = n, now
        if original != scope or n != seq + 1 or not 0 < now - ms <= 250 or now - start > 1200:
            return self._finish(state, "continuity")
        if not rows or len(rows) != len(prior):
            return self._finish(state, "unresolved_group")
        for i, (old, new) in enumerate(zip(prior, rows)):
            if old[0] != new[0] or not _same_site(old[1], new[1]) or not _similar(old[4], new[4]):
                return self._finish(state, "reference_changed")
            if i != target and (not _same_site(old[2], new[2]) or old[3] != new[3] or not _similar(old[5], new[5])):
                return self._finish(state, "peer_changed")
        old, new = prior[target], rows[target]
        a, b = old[2], new[2]
        expanded = not _same_site(a, b)
        if not all(
            abs(a[i] + a[i + 2] - b[i] - b[i + 2]) <= 0.12 * (a[i + 2] - a[i])
            and 0.95 <= (b[i + 2] - b[i]) / (a[i + 2] - a[i]) <= 1.4
            for i in (0, 1)
        ):
            return self._finish(state, "target_moved")
        # A temporary enlargement of this one control can be observed for
        # diagnostics. It still invalidates all pending model authorizations.
        if report.get("reset"):
            if not (expanded or self.expanded):
                return self._finish(state, "layout_changed")
            self.pulses += 1
        self.expanded = expanded
        if self.changed is None:
            if _same_reading(old[5], new[5]):
                return
            self.changed = new
        if new[3] != self.changed[3] or not _similar(new[5], self.changed[5]):
            return self._finish(state, "transient_change")
        self.settled = 0 if expanded else self.settled + 1
        if self.settled >= 2 and report["stable_frames"] >= 2 and not report.get("reset"):
            self._finish(state, "isolated_change", "now_matches" if new[3] == "match" else "still_differs")


class ClickWindow:
    """One visual comparison per uninterrupted request. Never clears sent receipts."""

    def __init__(self, log):
        self.log = log
        self.generation = 0
        self.last = self.key = None
        self.requested = None
        self.declined = set()

    @staticmethod
    def _identity(state, speech, report, pairs, item):
        if (
            not item
            or item["op"] != "click"
            or not speech.ready
            or type(speech.revision) is not int
            or not state.get("stream")
            or state.get("reset")
            or state["phase"] == "baseline"
            or not report
            or report.get("ms") != state["ms"]
            or report.get("reset")
            or report["status"] != "observed"
            or report.get("stable_frames", 0) < 2
            or (pairs and (pairs["matches"] or pairs["ambiguous"] or pairs["dropped"]))
        ):
            return None
        sites = CycleFeedback._rows(report)
        if not sites or any(r["stable_frames"] < 2 for r in report["comparisons"]):
            return None
        return (
            state["stream"],
            state["epoch"],
            speech.revision,
            item["generation"],
            item["signature"],
            item["tone"],
            item["reference"],
            tuple(sites),
        )

    def update(self, state, speech, report, pairs, item):
        identity = self._identity(state, speech, report, pairs, item)
        if self.last:
            previous, seq, ms = self.last
            if previous != identity or seq + 1 != state["seq"] or not 0 < state["ms"] - ms <= 250:
                self.generation += 1
                self.log(event="comparison_retire", seq=state["seq"], generation=self.generation)
        self.last = self.key = None
        if identity:
            self.last = identity, state["seq"], state["ms"]
            self.key = state["epoch"], "click", item["signature"], item["tone"], item["reference"], self.generation
        return self.key

    def current(self, scope, state, speech):
        if self.last is None or self.key != scope or not speech.ready:
            return False
        identity, seq, ms = self.last
        return (
            identity[:3] == (state["stream"], state["epoch"], speech.revision)
            and (seq, ms) == (state["seq"], state["ms"])
            and not state.get("reset")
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
        self.click_window = ClickWindow(log)
        self.feedback = CycleFeedback(log)
        self._closed = False

    def flush(self):
        if self.stream and not self._closed:
            self._closed = True
            report = self.feedback._effect("finish")
            try:
                self.log(event="cycle_effect", disabled=report is None, **(report or {}))
            except Exception:
                self.feedback.effect = None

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
        self.feedback._effect("interrupt", "interrupted")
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
                self.feedback._effect("interrupt", "stale_report")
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
        if self.stream:
            self.feedback.observe(state, report, pairs, self.generation)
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
        if offer["op"] == "click" and self.feedback.current:
            self.feedback._effect("freeze", offer)
        return offer

    def receipt(self, item):
        if item.get("generation", self.generation) != self.generation:
            self.feedback._effect("interrupt", "late_receipt")
            return
        if item["op"] == "drag":
            self.feedback._effect("interrupt", "other_receipt")
            self.consumed.add(item["signature"])
        else:
            self.feedback.receipt(item)
            self.tones.setdefault(item["signature"], []).append((item["reference"], item["tone"]))
