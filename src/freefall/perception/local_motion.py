"""Frame-local independently translating silhouettes in a fixed screen crop.

Coordinates are full-frame pixels, boxes half-open XYXY, velocity pixels/s.
Each track is supported by adjacent images, never an extrapolation through
a missing detection. No task, direction, appearance or input policy is needed.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import hypot, isfinite

import cv2 as cv
import numpy as np

from .visual_change import _validate


def _change(now, old):
    delta = cv.absdiff(now, old)
    return cv.bitwise_not(cv.inRange(delta, (0, 0, 0), (14, 14, 14)))


def _camera(old, now, changed):
    """Reject widespread scene changes and distributed coherent flow."""
    ratio = cv.countNonZero(changed) / changed.size
    if ratio > 0.28:
        return True
    spread = cv.resize(changed, (5, 5), interpolation=cv.INTER_AREA)
    if np.count_nonzero(spread >= 3) < 6:
        return False
    a = cv.cvtColor(old, cv.COLOR_BGR2GRAY)
    b = cv.cvtColor(now, cv.COLOR_BGR2GRAY)
    h, w = a.shape
    p = cv.goodFeaturesToTrack(a, 64, 0.015, max(3, min(h, w) / 24), blockSize=5)
    if p is None or len(p) < 6:
        return ratio > 0.15
    q, status, error = cv.calcOpticalFlowPyrLK(
        a, b, p, None, winSize=(15, 15), maxLevel=2, criteria=(cv.TERM_CRITERIA_EPS | cv.TERM_CRITERIA_COUNT, 12, 0.05)
    )
    valid = (status[:, 0] == 1) & (error[:, 0] < 22)
    points = p[valid, 0]
    if len(points) < 6:
        return ratio > 0.15
    shifts = q[valid, 0] - points
    shared = np.median(shifts, axis=0)
    amount = float(np.linalg.norm(shared))
    if amount < 0.85:
        return False
    coherent = np.linalg.norm(shifts - shared, axis=1) <= max(1.2, 0.2 * amount)
    if coherent.mean() < 0.62:
        return False
    voters = points[coherent]
    span = np.ptp(voters, axis=0)
    tiles = np.floor(voters / [w, h] * 4).astype(int)
    return bool(span[0] > 0.35 * w and span[1] > 0.35 * h and len(np.unique(tiles, axis=0)) >= 5)


@dataclass
class _Region:
    box: tuple
    center: tuple
    tone: tuple
    area: int
    mask: np.ndarray


def _regions(frame, change):
    """Independently recover silhouettes on each side of the same difference."""
    h, w = change.shape
    edge = cv.Canny(frame, 18, 48, L2gradient=True)
    contours = cv.findContours(edge, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    active = []
    for contour in sorted(contours, key=cv.contourArea, reverse=True)[:384]:
        x, y, a, b = cv.boundingRect(contour)
        r, t = x + a, y + b
        if min(a, b) < 4 or max(a, b) > 7 * min(a, b) or a * b > 0.10 * w * h or x == 0 or y == 0 or r >= w or t >= h:
            continue
        if cv.contourArea(contour) < 0.38 * a * b:
            continue
        center = ((x + r - 1) * 0.5, (y + t - 1) * 0.5)
        if any(hypot(center[0] - s.center[0], center[1] - s.center[1]) < 0.25 * min(a, b) for s in active):
            continue
        patch = change[y:t, x:r]
        if cv.countNonZero(patch) < max(3, 0.4 * min(a, b)):
            continue
        mask = np.zeros_like(patch)
        cv.drawContours(mask, [contour], -1, 255, cv.FILLED, offset=(-x, -y))
        area = cv.countNonZero(mask)
        if cv.countNonZero(cv.bitwise_and(mask, patch)) < max(3, 0.3 * min(a, b)):
            continue
        core = cv.erode(mask, None, borderType=cv.BORDER_CONSTANT, borderValue=0)
        tone = cv.mean(frame[y:t, x:r], mask=core if cv.countNonZero(core) else mask)[:3]
        active.append(_Region((x, y, r, t), center, tone, area, mask))
        if len(active) >= 40:
            break
    return active


def _agreement(old, now, a, b, change):
    """Does the measured translation explain changed pixels on both sides?"""
    l, t, r, d = a.box
    x, y, u, v = b.box
    # Crop to a common shape after translation. No image search or stored
    # target representation: the two visible bounds determine the alignment.
    w, h = min(r - l, u - x), min(d - t, v - y)
    left = old[t : t + h, l : l + w]
    right = now[y : y + h, x : x + w]
    overlap = cv.bitwise_and(a.mask[:h, :w], b.mask[:h, :w])
    support = cv.countNonZero(overlap)
    if support < 0.77 * max(a.area, b.area):
        return None
    error = cv.bitwise_not(cv.inRange(cv.absdiff(left, right), (0, 0, 0), (27, 27, 27)))
    bad = cv.bitwise_and(error, overlap)
    aligned = 1 - cv.countNonZero(bad) / support
    if aligned < 0.70:
        return None
    improvements = []
    for patch in (change[t : t + h, l : l + w], change[y : y + h, x : x + w]):
        visible = cv.bitwise_and(patch, overlap)
        n = cv.countNonZero(visible)
        if n < 3:
            return None
        improvements.append(1 - cv.countNonZero(cv.bitwise_and(visible, bad)) / n)
    explained = min(improvements)
    if explained < 0.55:
        return None
    return 0.55 * aligned + 0.45 * explained


def _best(costs):
    if not costs:
        return None
    ranked = sorted(costs)
    if len(ranked) > 1 and ranked[1][0] - ranked[0][0] < 0.13:
        return None
    return ranked[0][1]


def _pairs(old, now, changed, tracks, ms):
    prior = _regions(old, changed)
    latest = _regions(now, changed)
    before = [[] for a in prior]
    after = [[] for b in latest]
    evidence = {}
    size = max(changed.shape)
    for i, a in enumerate(prior):
        x, y, r, d = a.box
        width, height = r - x, d - y
        history = tracks.get(a.box)
        predicted = None
        if history:
            _, samples, _ = history
            t, c = samples[-2]
            ratio = (ms - samples[-1][0]) / (samples[-1][0] - t)
            predicted = ((a.center[0] - c[0]) * ratio, (a.center[1] - c[1]) * ratio)
        for j, b in enumerate(latest):
            l, t, u, v = b.box
            if (
                min(a.area, b.area) < 0.75 * max(a.area, b.area)
                or abs(u - l - width) > max(1, 0.20 * width)
                or abs(v - t - height) > max(1, 0.20 * height)
            ):
                continue
            tone = max(abs(p - q) for p, q in zip(a.tone, b.tone, strict=True))
            if tone > 38:
                continue
            dx, dy = b.center[0] - a.center[0], b.center[1] - a.center[1]
            distance = hypot(dx, dy)
            if distance < 0.9 or distance > 0.3 * size:
                continue
            if predicted:
                radius = max(2.2, 0.55 * hypot(*predicted))
                error = hypot(dx - predicted[0], dy - predicted[1])
                if error > radius or dx * predicted[0] + dy * predicted[1] <= 0:
                    continue
            else:
                radius = max(2.8 * max(width, height), 0.10 * size)
                error = distance
                if error > radius:
                    continue
            agreement = _agreement(old, now, a, b, changed)
            if agreement is None:
                continue
            cost = error / radius + tone / 90 + 1 - agreement
            before[i].append((cost, j))
            after[j].append((cost, i))
            evidence[i, j] = agreement
    for i, choices in enumerate(before):
        j = _best(choices)
        if j is not None and _best(after[j]) == i:
            yield prior[i], latest[j], evidence[i, j]


class LocalMotion:
    """Feed consecutive BGR frames. At least two measured steps support a track."""

    def __init__(self, *, max_gap_ms=180):
        if not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("expected positive maximum gap")
        self.max_gap_ms = max_gap_ms
        self._last = None
        self._tracks = {}
        self._serial = 0

    def feed(self, image, ms, *, seq, epoch, box):
        _validate(image, ms)
        h, w = image.shape[:2]
        if type(seq) is not int or type(epoch) is not int or min(epoch, seq) < 0:
            raise ValueError("invalid epoch or sequence")
        if not isinstance(box, (tuple, list)) or len(box) != 4 or not all(type(i) is int for i in box):
            raise ValueError("expected an integer XYXY viewport")
        x, y, r, b = box
        if not 0 <= x < r <= w or not 0 <= y < b <= h:
            raise ValueError("viewport outside frame")
        reset = "initial"
        if self._last is not None:
            index, source, t, shape, previous, old = self._last
            if source > epoch or (source == epoch and (index >= seq or t >= ms)):
                raise ValueError("non-increasing frame order")
            if source != epoch:
                reset = "epoch"
            elif shape != image.shape:
                reset = "resize"
            elif previous != tuple(box):
                reset = "viewport"
            elif seq != index + 1:
                reset = "missing_frame"
            elif ms - t > self.max_gap_ms:
                reset = "time_gap"
            else:
                reset = None
        scale = min(1, 384 / max(r - x, b - y))
        tw, th = max(1, round(scale * (r - x))), max(1, round(scale * (b - y)))
        now = cv.resize(image[y:b, x:r], (tw, th), interpolation=cv.INTER_AREA if scale < 0.55 else cv.INTER_LINEAR)
        self._last = (seq, epoch, ms, image.shape, tuple(box), now)
        out = dict(ms=ms, seq=seq, epoch=epoch, box=list(box), tracks=[], reset=reset, reason=reset)
        if reset or min(tw, th) < 12:
            self._tracks.clear()
            if not reset:
                out["reason"] = "insufficient_resolution"
            return out
        changed = _change(now, old)
        if not cv.countNonZero(changed):
            self._tracks.clear()
            out["reason"] = "stationary"
            return out
        if _camera(old, now, changed):
            self._tracks.clear()
            out.update(reason="global_motion", reset="global_motion")
            return out
        sx, sy = (r - x) / tw, (b - y) / th
        current = {}
        for prior, region, agreement in _pairs(old, now, changed, self._tracks, ms):
            if prior.box in self._tracks:
                ident, samples, scores = self._tracks[prior.box]
            else:
                self._serial += 1
                ident, samples, scores = self._serial, [(t, prior.center)], []
            samples = samples[-3:] + [(ms, region.center)]
            scores = scores[-2:] + [agreement]
            current[region.box] = (ident, samples, scores)
            if len(samples) < 3:
                continue
            start, first = samples[0]
            cx, cy = region.center
            vx = 1000 * sx * (cx - first[0]) / (ms - start)
            vy = 1000 * sy * (cy - first[1]) / (ms - start)
            l, top, u, v = region.box
            out["tracks"].append(
                dict(
                    id=ident,
                    center=[round(x + (cx + 0.5) * sx - 0.5, 2), round(y + (cy + 0.5) * sy - 0.5, 2)],
                    box=[round(x + l * sx), round(y + top * sy), round(x + u * sx), round(y + v * sy)],
                    velocity=[round(vx, 2), round(vy, 2)],
                    bgr=[round(q) for q in region.tone],
                    confidence=round(min(scores) * min(1, len(scores) / 3), 3),
                    samples=len(samples),
                    evidence=dict(duration_ms=ms - start, agreement=round(min(scores), 3)),
                )
            )
        self._tracks = current
        out["tracks"].sort(key=lambda row: (-row["confidence"], row["id"]))
        out["reason"] = "observed" if out["tracks"] else "unconfirmed"
        return out
