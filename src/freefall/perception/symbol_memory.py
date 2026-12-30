"""Bounded visual references for separated views of the same interaction.

Remember a relevant observation, then match each reference to a newly
measured candidate set. Multiple references may denote the same symbol.
This is appearance evidence, not a claim of continuous physical identity.
Explicit boxes allow any outline. The optional detector proposes compact
rounded regions when no upstream proposals are available.
"""

from __future__ import annotations

from math import hypot, isfinite, pi
from numbers import Integral

import cv2 as cv
import numpy as np

from .visual_change import _validate


def _box(image, box):
    if len(box) != 4 or any(not isinstance(i, Integral) or isinstance(i, bool) for i in box):
        raise ValueError("expected integer xyxy box")
    x, y, r, b = map(int, box)
    if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]):
        raise ValueError("box outside image")
    return x, y, r, b


def propose_symbols(image):
    """Find compact contours independently of orientation, palette or position."""
    _validate(image, 0)
    h, w = image.shape[:2]
    proposals = []
    kernel = np.ones((3, 3), np.uint8)
    a, b, c = cv.split(image)
    chroma = cv.subtract(cv.max(cv.max(a, b), c), cv.min(cv.min(a, b), c))
    for plane in (a, b, c, chroma):
        channel = cv.GaussianBlur(plane, (5, 5), 1.0)
        edges = cv.morphologyEx(cv.Canny(channel, 20, 55), cv.MORPH_CLOSE, kernel)
        for c in cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            (x, y), radius = cv.minEnclosingCircle(c)
            if not max(6, 0.018 * min(h, w)) < radius < 0.25 * min(h, w):
                continue
            fill = cv.contourArea(c) / (pi * radius * radius)
            if fill > 0.78:
                proposals.append((fill, round(x), round(y), round(radius)))
    found = []
    for _, x, y, r in sorted(proposals, reverse=True):
        if x - r < 0 or x + r > w or y - r < 0 or y + r > h:
            continue
        if not any(hypot(u - x, v - y) < min(s, r) * 0.25 for u, v, s in found):
            found.append((x, y, r))
    return sorted((x - r, y - r, x + r, y + r) for x, y, r in found)


_AXIS = np.linspace(-0.85, 0.85, 32, dtype=np.float32)
_X, _Y = np.meshgrid(_AXIS, _AXIS)
_INNER = _X**2 + _Y**2 < 0.85**2


def _describe(image, box):
    x, y, r, b = box
    if min(r - x, b - y) < 10:
        return None
    u = (x + r + _X * (r - x)) / 2
    v = (y + b + _Y * (b - y)) / 2
    samples = cv.remap(image, u, v, cv.INTER_LINEAR)[_INNER].astype(np.float32)
    tone = np.median(samples, axis=0)
    detail = samples - tone
    strength = np.linalg.norm(detail, axis=1)
    if strength.std() < 6:
        return None
    strength -= strength.mean()
    return samples, tone, detail / np.linalg.norm(detail), strength / np.linalg.norm(strength)


def _score(a, b):
    # The signed residual captures both ink and background. A second,
    # discounted contrast-only comparison tolerates changed attributes.
    signed = np.vdot(a[2], b[2])
    tone = 1 - np.mean(np.abs(a[0] - b[0])) / 128
    return float(min(1.0, max(0.0, 0.65 * signed + 0.35 * tone, 0.88 * np.vdot(a[3], b[3]))))


class SymbolMemory:
    """One interaction per instance. Both calls require a fresh frame.

    Store only observations selected by the caller, not every frame.
    Gaps are allowed for visual retrieval. End an interaction with reset()
    or a new epoch. On ambiguity the result has no actionable box.
    """

    def __init__(self, *, ttl_ms=120_000, capacity=96):
        if not isfinite(ttl_ms) or ttl_ms <= 0 or type(capacity) is not int or capacity < 1:
            raise ValueError("positive finite lifetime and positive capacity required")
        self.ttl_ms = ttl_ms
        self.capacity = capacity
        self._serial = 0
        self.reset()

    def reset(self):
        self._records = []
        self._last = None

    def _observe(self, image, ms, epoch, seq, boxes):
        _validate(image, ms)
        if type(epoch) is not int or type(seq) is not int or min(epoch, seq) < 0:
            raise ValueError("invalid epoch or sequence")
        if self._last:
            old, index, stamp = self._last
            if epoch != old:
                self.reset()
            elif seq <= index or ms <= stamp:
                self.reset()
                return "discontinuity", []
        self._last = epoch, seq, ms
        self._records = [(src, d) for src, d in self._records if ms - src["ms"] < self.ttl_ms]
        boxes = propose_symbols(image) if boxes is None else boxes
        unique = {}
        for box in boxes:
            unique[_box(image, box)] = None
            if len(unique) > self.capacity:
                return "overflow", []
        return "observed", [(b, _describe(image, b)) for b in unique]

    def remember(self, image, ms, epoch, seq, boxes=None):
        status, candidates = self._observe(image, ms, epoch, seq, boxes)
        textured = [(b, d) for b, d in candidates if d is not None]
        if len(self._records) + len(textured) > self.capacity:
            return dict(status="overflow", symbols=[])
        saved = []
        for box, descriptor in textured:
            self._serial += 1
            src = dict(id=self._serial, box=box, ms=ms, epoch=epoch, seq=seq)
            self._records.append((src, descriptor))
            saved.append(src.copy())
        return dict(status=status, symbols=saved)

    def match(self, image, ms, epoch, seq, boxes=None):
        status, candidates = self._observe(image, ms, epoch, seq, boxes)
        rows = []
        if status != "observed":
            return dict(status=status, matches=[])
        for src, ref in self._records:
            ranked = sorted(
                ((_score(ref, desc), box, desc[1]) for box, desc in candidates if desc is not None),
                reverse=True,
            )
            score = ranked[0][0] if ranked else 0.0
            margin = score - (ranked[1][0] if len(ranked) > 1 else 0.0)
            reason = "weak" if score < 0.60 else "ambiguous" if margin < 0.15 else "matched"
            row = dict(source=src.copy(), status=reason, score=score, margin=margin, box=None, tone_delta=None)
            if reason == "matched":
                _, row["box"], tone = ranked[0]
                row["tone_delta"] = (tone - ref[1]).tolist()
            rows.append(row)
        return dict(status=status, matches=rows)


def spanning_stroke(image, box):
    """Measure a long line crossing a text region. Semantics require independent context."""
    _validate(image, 0)
    x, y, r, b = _box(image, box)
    w, h = r - x, b - y
    if min(w, h) < 8:
        return None
    u, v = max(0, x - w // 5), max(0, y - h // 3)
    patch = image[v : b + h // 3, u : r + w // 5]
    detector = cv.createLineSegmentDetector()
    best = None
    # Chroma can isolate a line which crosses alternating bright and dark glyphs.
    for channel in (*cv.split(patch), np.ptp(patch, axis=2)):
        lines = detector.detect(channel)[0]
        if lines is None:
            continue
        for a, c, d, e in lines.reshape(-1, 4).tolist():
            if d < a:
                a, c, d, e = d, e, a, c
            cover = (min(d + u, r) - max(a + u, x)) / w
            if cover < 0.75 or abs(e - c) > h:
                continue
            mid = (c + v + ((x + r) / 2 - a - u) * (e - c) / (d - a) - y) / h
            if 0.15 <= mid <= 0.85 and (not best or cover > best["coverage"]):
                best = dict(coverage=cover, line=[a + u, c + v, d + u, e + v])
    return best
