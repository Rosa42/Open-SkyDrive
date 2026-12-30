"""Causal visual crossings of stationary rows and columns of visible text.

A target is an observed box, not an inferred activation area. Coordinates are
source pixels (half-open XYXY), velocities pixels/second. Forecast windows use
the capture clock in ms and are conditional on continued uniform motion.
No semantic labels are invented when the current frame lacks OCR evidence.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from math import ceil, floor, hypot, isfinite

import cv2 as cv
import numpy as np

from .controls import _area, _captions, _center, _intersection, _iou, _objects, _size, _surface_boxes
from .repeated_controls import measure as measure_repeated
from .visual_change import _validate


def _labels(image, objects, state, ttl):
    """Only current unambiguous text with visible contrast can name a site."""
    now = state["ms"]
    visible = []
    for obj in objects:
        text = obj.get("text")
        if not isinstance(text, str) or not text.strip():
            continue
        stamp = obj.get("evidence", {}).get("text", {})
        if not 0 <= now - stamp.get("ms", now) <= ttl or stamp.get("seq", 0) > state["seq"]:
            continue
        l, t, r, b = obj["box"]
        if max(cv.meanStdDev(image[t:b, l:r])[1].ravel()) < 6:
            continue
        visible.append(obj)
    return [s for s in _captions(visible) if s["text"].isalnum()][:48]


def _targets(labels, outlines):
    """Recover containing shapes without enlarging a label across a neighbour."""
    sites = []
    for label in labels:
        rect = label["box"]
        area = _area(rect)
        choices = [
            box
            for box in outlines
            if area * 1.2 <= _area(box)
            and _intersection(rect, box) >= 0.8 * area
            and not any(
                other is not label and _intersection(other["box"], box) > 0.5 * _area(other["box"]) for other in labels
            )
        ]
        box = min(choices, key=_area, default=rect)
        sites.append(
            dict(
                id=label["text_ids"][0],
                text=label["text"],
                box=list(box),
                label_box=list(rect),
                source="outline" if choices else "text",
                axes=[],
            )
        )
    # A repeated row supports vertical crossings, a column horizontal ones.
    for i, a in enumerate(sites):
        for b in sites[i + 1 :]:
            sa, sb = _size(a["box"]), _size(b["box"])
            if any(max(x, y) > 2.4 * min(x, y) for x, y in zip(sa, sb, strict=True)):
                continue
            d = [abs(x - y) for x, y in zip(_center(a["box"]), _center(b["box"]), strict=True)]
            for axis in (0, 1):
                across = 1 - axis
                if d[axis] > 0.35 * min(sa[axis], sb[axis]):
                    continue
                if not 0.44 * (sa[across] + sb[across]) <= d[across] <= 20 * max(*sa, *sb):
                    continue
                for site in (a, b):
                    name = "xy"[axis]
                    if name not in site["axes"]:
                        site["axes"].append(name)
    return [s for s in sites if s["axes"]]


def _supplement(image, labels, objects, existing):
    """Only a fresh, separately observed label can bind an exposed strip."""
    supported = {s["id"] for s in existing if s["source"] == "outline"}
    readable = {
        o["id"]
        for o in objects
        if o.get("status") in ("observed", "tracked") and {"seq", "ms"} <= o.get("evidence", {}).get("text", {}).keys()
    } - supported
    unresolved = [label for label in labels if len(label["text_ids"]) == 1 and label["text_ids"][0] in readable]
    if not unresolved:
        return []
    candidates = []
    for region in measure_repeated(image):
        if len(region["label_boxes"]) != 1:
            continue
        glyph = region["label_boxes"][0]
        surface = region["surface"]
        hits = [
            label
            for label in unresolved
            if _iou(glyph, label["box"]) >= 0.40 and _intersection(label["box"], surface) >= 0.8 * _area(label["box"])
        ]
        if len(hits) == 1:
            candidates.append((hits[0], surface))
    return [box for label, box in candidates if sum(other is label for other, _ in candidates) == 1]


def _delta(now, old):
    # Contrast change in any channel. No hue assumptions.
    return cv.bitwise_not(cv.inRange(cv.absdiff(now, old), (0, 0, 0), (20, 20, 20)))


def _patch(image, box):
    l, t, r, b = box
    patch = image[t:b, l:r]
    if max(r - l, b - t) > 96:
        return cv.resize(patch, (min(96, r - l), min(96, b - t)), interpolation=cv.INTER_AREA)
    return patch


def _consistent(image, box, reference, moving, *, glyph):
    """Ignore only the covered area of a measured, continuing trajectory."""
    current = _patch(image, box)
    # Recheck at the contrast sensitivity of the outline detector, not
    # the stronger motion threshold. Otherwise faint erased rims persist.
    if cv.norm(current, reference, cv.NORM_INF) <= 10:
        return True
    change = cv.bitwise_not(cv.inRange(cv.absdiff(current, reference), (0, 0, 0), (10, 10, 10)))
    l, t, r, b = box
    h, w = change.shape
    visible = np.full_like(change, 255)
    for x, y, u, v in moving:
        if x >= r or y >= b or u <= l or v <= t:
            continue
        x0, y0 = max(0, (x - l) * w // (r - l)), max(0, (y - t) * h // (b - t))
        x1, y1 = ceil((u - l) * w / (r - l)), ceil((v - t) * h / (b - t))
        visible[y0:y1, x0:x1] = 0
    remaining = cv.countNonZero(visible)
    if glyph and (remaining < 0.35 * change.size or max(cv.meanStdDev(current, mask=visible)[1].ravel()) < 6):
        return False
    fraction = 0.015 if glyph else 0.08
    return cv.countNonZero(cv.bitwise_and(change, visible)) <= fraction * remaining


def _rims(image, boxes):
    """Keep narrow bands around measured edges, including any inner inset."""
    h, w = image.shape[:2]
    pad = max(4, ceil(4 * max(w, h) / 896))
    for l, t, r, b in boxes:
        for x in (l, r):
            yield (max(x - pad, 0), t, min(x + pad, w), b)
        for y in (t, b):
            yield (l, max(y - pad, 0), r, min(y + pad, h))


def _edge_patches(image, boxes):
    return {box: _patch(image, box).copy() for box in _rims(image, boxes)}


def _edges_match(image, edges, moving):
    return all(_consistent(image, box, patch, moving, glyph=False) for box, patch in edges.items())


def _foreground(im, ref, recent, source_shape, objects):
    """Use an older reference for full silhouettes and adjacent change for recency.

    An old footprint is never enough on its own. Current shape proposals can
    supplement the reference where foreground objects touched one another.
    """
    h, w = im.shape[:2]
    H, W = source_shape[:2]
    active = cv.morphologyEx(_delta(im, ref), cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = cv.findContours(active, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    boxes = []
    for obj in objects:
        if obj.get("text"):
            continue
        l, t, r, b = obj["box"]
        boxes.append((round(l * w / W), round(t * h / H), round(r * w / W), round(b * h / H)))
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:128]:
        x, y, a, b = cv.boundingRect(c)
        boxes.append((x, y, x + a, y + b))
    accepted = []
    for rect in dict.fromkeys(boxes):
        l, t, r, b = rect
        a, d = r - l, b - t
        if min(a, d) < 3 or a * d > 0.1 * w * h or max(a, d) > 12 * min(a, d):
            continue
        if cv.countNonZero(recent[t:b, l:r]) < max(3, 0.25 * min(a, d)):
            continue
        if cv.countNonZero(active[t:b, l:r]) < 0.18 * a * d:
            continue
        box = [round(l * W / w), round(t * H / h), round(r * W / w), round(b * H / h)]
        if any(_iou(box, other) > 0.48 for other, _ in accepted):
            continue
        accepted.append((box, cv.mean(im[t:b, l:r])[:3]))
        if len(accepted) >= 48:
            break
    return accepted


@dataclass
class _Track:
    id: int
    samples: list = field(default_factory=list)
    tone: tuple = ()
    stages: dict = field(default_factory=dict)

    @property
    def box(self):
        return self.samples[-1][1]

    def update(self, ms, box, tone):
        self.samples = self.samples[-4:] + [(ms, box)]
        self.tone = tone
        return self

    def match(self, ms, box, tone, size):
        old = _size(self.box)
        ratios = [max(a / b, b / a) for a, b in zip(_size(box), old, strict=True)]
        if max(ratios) > 1.42:
            return None
        change = max(abs(a - b) for a, b in zip(tone, self.tone, strict=True))
        if change > 75:
            return None
        px, py = _center(self.box)
        x, y = _center(box)
        allowance = max(max(old) * 2.5, size * 0.085)
        if len(self.samples) > 1:
            last = self.samples[-1][0]
            t, prior = self.samples[-2]
            u, v = _center(prior)
            scale = (ms - last) / (last - t)
            px, py = px + (px - u) * scale, py + (py - v) * scale
            allowance = max(4, 0.85 * max(old), size * 0.018)
        error = hypot(x - px, y - py)
        if error > allowance:
            return None
        return error / allowance + change / 180 + 0.5 * (max(ratios) - 1)


def _unique(costs):
    if not costs:
        return None
    ranked = sorted(costs)
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.12:
        return None
    return ranked[0][1]


def _matches(tracks, proposals, ms, size):
    left = [[] for _ in tracks]
    right = [[] for _ in proposals]
    for i, t in enumerate(tracks):
        for j, (box, tone) in enumerate(proposals):
            cost = t.match(ms, box, tone, size)
            if cost is not None:
                left[i].append((cost, j))
                right[j].append((cost, i))
    # No continuation when the best pairing is tied or not reciprocal.
    for j, options in enumerate(right):
        i = _unique(options)
        yield tracks[i] if i is not None and _unique(left[i]) == j else None


def _motion(track):
    """Require a run of measured advances and bound deviations from the chord."""
    samples = track.samples
    if len(samples) < 3:
        return None
    # A growing patch can have a moving centroid without translating.
    for spans in zip(*(_size(box) for _, box in samples), strict=True):
        if max(spans) - min(spans) > max(2, 0.25 * min(spans)):
            return None
    t, first = samples[0]
    ms, last = samples[-1]
    origin = _center(first)
    velocity = [(x - u) / (ms - t) for x, u in zip(_center(last), origin, strict=True)]
    axis = int(abs(velocity[1]) > abs(velocity[0]))
    speed = abs(velocity[axis])
    if speed * (ms - t) < max(3, 0.18 * _size(last)[axis]) or abs(velocity[1 - axis]) > 0.7 * speed:
        return None
    direction = 1 if velocity[axis] > 0 else -1
    previous = t
    old = origin[axis]
    uncertainty = 1.5
    speeds = []
    for stamp, box in samples[1:]:
        center = _center(box)
        residual = max(abs(center[k] - origin[k] - (stamp - t) * velocity[k]) for k in (0, 1))
        step = direction * (center[axis] - old)
        dt = stamp - previous
        if (
            step <= 0
            or abs(step - speed * dt) > max(1.5, 0.32 * speed * dt)
            or residual > max(1.8, 0.12 * speed * (ms - t))
        ):
            return None
        speeds.append(step / dt)
        uncertainty = max(uncertainty, residual)
        previous, old = stamp, center[axis]
    return axis, direction, velocity, min(speeds), max(speeds), uncertainty


def _distance(box, target, axis, direction):
    if direction > 0:
        return target[axis] - box[axis + 2], target[axis + 2] - box[axis]
    return box[axis] - target[axis + 2], box[axis + 2] - target[axis]


def _overlap(box, target, k, shift=0):
    share = min(box[k + 2] + shift, target[k + 2]) - max(box[k] + shift, target[k])
    return max(0, share) / min(_size(box)[k], _size(target)[k])


def _events(track, motion, targets, horizon):
    axis, direction, velocity, slow, fast, uncertainty = motion
    previous, prior = track.samples[-2]
    ms, box = track.samples[-1]
    across = 1 - axis
    candidates = []
    for site in targets:
        if "xy"[axis] not in site["axes"]:
            continue
        target = site["box"]
        key = (site["id"], site["text"], axis, direction)
        stage = track.stages.get(key)
        near, far = _distance(box, target, axis, direction)
        last_near, last_far = _distance(prior, target, axis, direction)
        eta = max(0, near) / abs(velocity[axis])
        overlap = _overlap(box, target, across, eta * velocity[across])
        if overlap < 0.60 or eta > horizon:
            continue
        if far <= 0:
            if stage != "arrived" or last_far <= 0 or last_near >= 0:
                continue
            kind = "departed"
        elif near < 0:
            if last_near < 0 or stage in ("arrived", "departed"):
                continue
            kind = "arrived"
        elif stage not in ("arrived", "departed"):
            kind = "approaching"
        else:
            continue
        if kind == "approaching":
            # Include observed step variation and positional error. These are
            # sensitivity bounds, not a guarantee of future motion.
            low = max(0, near - uncertainty) / fast
            high = (near + uncertainty) / slow
            if min(_overlap(box, target, across, dt * velocity[across]) for dt in (low, high)) < 0.50:
                continue
            window = [floor(ms + low), ceil(ms + high)]
        else:
            window = [floor(previous), ceil(ms)]
        event = dict(
            kind=kind,
            track_id=track.id,
            target_id=site["id"],
            text=site["text"],
            axis="xy"[axis],
            box=list(box),
            target_box=list(target),
            velocity=[round(v * 1000, 2) for v in velocity],
            ms=ms,
            eta_ms=round(eta, 2),
            window_ms=window,
            samples=len(track.samples),
            overlap=round(_intersection(box, target) / min(_area(box), _area(target)), 3),
            transverse_overlap=round(overlap, 3),
            confidence=round(overlap * (slow / fast) * min(1, len(track.samples) / 4), 3),
        )
        candidates.append((key, event))
    for key, event in candidates:
        # A broad body covering adjacent targets in the same row is ambiguous.
        if any(
            other is not event and _overlap(event["target_box"], other["target_box"], axis) > 0.5
            for _, other in candidates
        ):
            continue
        changed = track.stages.get(key) != event["kind"]
        track.stages[key] = event["kind"]
        yield event, changed


class CrossingStream:
    """One visual source. Missing observations end a trajectory immediately."""

    def __init__(self, *, max_gap_ms=180, horizon_ms=300, label_ttl_ms=8000):
        if not all(isfinite(v) and v > 0 for v in (max_gap_ms, horizon_ms, label_ttl_ms)):
            raise ValueError("expected positive finite intervals")
        self.max_gap = max_gap_ms
        self.horizon = horizon_ms
        self.ttl = label_ttl_ms
        self._last = None
        self._serial = 0
        self._glyphs = {}
        self._pending = {}
        self._clear()

    def _clear(self):
        self._sites = {}
        self._layout = None
        self._outlines = []
        self._watched = {}
        self._edges = {}
        self._supplied = {}
        self._reference = None
        self._recent = None
        self._tracks = []

    def _current_labels(self, image, state, objects, labels, moving):
        """An unchanged OCR packet is not a fresh reading of a changed mark."""
        stamps = {o["id"]: o.get("evidence", {}).get("text", {}) for o in objects}
        pending, current = {}, []
        for label in labels:
            key = label["text_ids"][0]
            stamp = stamps[key]
            box = tuple(label["box"])
            old = self._glyphs.pop(key, None)
            if old is not None:
                self._glyphs[key] = old
            if old and old[:2] == (label["text"], box) and _consistent(image, box, old[2], moving, glyph=True):
                current.append(label)
                continue
            if old is not None:
                # A delayed reading may confirm an edit only if the new
                # appearance has been stable since its capture, without gaps.
                prior = self._pending.get(key)
                if not prior or prior[0] != box or not _consistent(image, box, prior[1], (), glyph=True):
                    prior = (box, _patch(image, box).copy(), state["seq"], state["ms"])
                if stamp.get("seq", -1) < prior[2] or stamp.get("ms", -1) < prior[3]:
                    pending[key] = prior
                    continue
            self._glyphs[key] = (label["text"], box, _patch(image, box).copy())
            current.append(label)
        self._pending = pending
        while len(self._glyphs) > 160:
            self._glyphs.pop(next(iter(self._glyphs)))
        return current

    def _detect(self, image, labels, objects, controls, moving):
        if len(labels) < 2:
            self._layout = None
            return []
        if controls is None:
            self._supplied.clear()
            signature = tuple((s["text"], tuple(s["box"])) for s in labels)
            refresh = signature != self._layout or not _edges_match(image, self._edges, moving)
            if refresh:
                self._outlines = _surface_boxes(image)
                if signature != self._layout:
                    self._watched.clear()
                self._layout = signature
            existing = _targets(labels, self._outlines)
            if refresh:
                # Continue watching a vanished rim for reappearance, but
                # never use a watched extent as a measured target.
                self._watched.update(
                    (tuple(s["label_box"]), tuple(s["box"])) for s in existing if s["source"] == "outline"
                )
                self._edges = _edge_patches(image, self._watched.values())
            extra = _supplement(image, labels, objects, existing)
            if not extra:
                return existing
            outlines = [*self._outlines, *extra]
        else:
            self._layout = None
            rows = controls.get("controls", []) if isinstance(controls, dict) else controls
            h, w = image.shape[:2]
            valid = _objects([dict(row, id=i) for i, row in enumerate(rows[:128]) if isinstance(row, dict)], w, h)
            outlines = [row["box"] for row in valid]
            sites = _targets(labels, outlines)
            used = {tuple(s["box"]) for s in sites if s["source"] == "outline"}
            # A repeated measurement may itself be stale. Do not replace
            # a rejected box with an unverified enclosing control.
            self._supplied = {box: self._supplied.get(box) or _edge_patches(image, [box]) for box in used}
            kept = [box for box, edges in self._supplied.items() if _edges_match(image, edges, moving)]
            return sites if len(kept) == len(used) else _targets(labels, kept)
        return _targets(labels, outlines)

    def feed(self, image, state, controls=None):
        """Use a SemanticStream packet paired with its current BGR image.

        Optionally pass the current control analysis to reuse measured outlines.
        Predictions refresh on each frame. Events contain transitions only.
        No departure is inferred from disappearance or a missed sample.
        """
        ms = state["ms"]
        _validate(image, ms)
        h, w = image.shape[:2]
        stream = state.get("stream")
        seq, epoch = state["seq"], state["epoch"]
        if type(seq) is not int or type(epoch) is not int or min(seq, epoch) < 0:
            raise ValueError("invalid frame order")
        if state.get("width", w) != w or state.get("height", h) != h:
            raise ValueError("frame dimensions do not match")
        reset = state.get("reset")
        if self._last is None:
            reset = "initial"
        else:
            source, old_epoch, old_seq, old_ms, shape = self._last
            if source != stream or epoch != old_epoch:
                reset = "source"
            elif seq <= old_seq or ms <= old_ms:
                raise ValueError("non-increasing frame order")
            elif image.shape != shape:
                reset = "resize"
            elif seq != old_seq + 1:
                reset = "missing_frame"
            elif ms - old_ms > self.max_gap:
                reset = "time_gap"
        if reset:
            self._clear()
            self._glyphs.clear()
            self._pending.clear()
        out = dict(
            stream=stream, seq=seq, epoch=epoch, ms=ms, reset=reset, targets=[], tracks=[], predictions=[], events=[]
        )
        objects = list(_objects(state.get("objects", []), w, h))
        labels = _labels(image, objects, state, self.ttl)
        self._last = (stream, epoch, seq, ms, image.shape)
        if len(labels) < 2:
            self._pending.clear()
            self._clear()
            return out
        scale = min(1, 640 / max(h, w))
        im = cv.resize(image, (max(1, round(w * scale)), max(1, round(h * scale))), interpolation=cv.INTER_LINEAR)
        motions = []
        if self._reference is not None:
            recent = _delta(im, self._recent)
            if cv.countNonZero(recent) > 0.25 * recent.size:
                out["reset"] = "scene_change"
            else:
                proposals = _foreground(im, self._reference, recent, image.shape, objects)
                matches = _matches(self._tracks, proposals, ms, max(w, h))
                for prior, (box, tone) in zip(matches, proposals, strict=True):
                    if prior is None:
                        self._serial += 1
                        prior = _Track(self._serial)
                    track = prior.update(ms, box, tone)
                    motions.append((track, _motion(track)))
        moving = [track.box for track, motion in motions if motion is not None]
        labels = self._current_labels(image, state, objects, labels, moving)
        sites = self._detect(image, labels, objects, controls, moving)
        if not sites:
            self._clear()
            return out
        out["targets"] = sites
        stable = []
        anchors = {}
        for site in sites:
            key = (site["id"], site["text"])
            prior = self._sites.get(key)
            if prior is not None and max(abs(a - b) for a, b in zip(site["box"], prior, strict=True)) <= 1:
                stable.append(site)
                anchors[key] = prior
            else:
                anchors[key] = tuple(site["box"])
        self._sites = anchors
        if self._reference is None or not stable or out["reset"]:
            self._reference = self._recent = im
            self._tracks = []
            return out
        self._recent = im
        stable_ids = {(s["id"], s["text"]) for s in stable}
        for track, motion in motions:
            track.stages = {key: v for key, v in track.stages.items() if key[:2] in stable_ids}
            if motion is None:
                continue
            out["tracks"].append(
                dict(
                    id=track.id,
                    box=list(track.box),
                    samples=len(track.samples),
                    velocity=[round(v * 1000, 2) for v in motion[2]],
                )
            )
            for event, changed in _events(track, motion, stable, self.horizon):
                if changed:
                    out["events"].append(event)
                if event["kind"] == "approaching":
                    out["predictions"].append(event)
        self._tracks = [track for track, _ in motions]
        return out
