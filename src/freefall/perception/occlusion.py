"""Short-lived translation of a previously visible region under partial occlusion.

The reference is immutable. Motion constrains search; observed, spatially
separated perimeter patches alone can support a returned box. Failures latch.
"""

from __future__ import annotations

from dataclasses import dataclass
from math import ceil, isfinite

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class _Part:
    x: int
    y: int
    channel: int
    template: np.ndarray
    patch: np.ndarray


def _parts(image, box, pad):
    l, t, r, b = box
    w, h = r - l, b - t
    a, c = min(44, w // 4), min(26, h // 4)
    # The corners include silhouettes. Interior strips can survive loss of
    # a corner or an independently changing background.
    for i in range(4):
        for j in range(4):
            if 0 < i < 3 and 0 < j < 3:
                continue
            x = round((w - a) * i / 3)
            y = round((h - c) * j / 3)
            if i in (0, 3) and j in (0, 3):
                x += pad if i else -pad
                y += pad if j else -pad
            patch = image[t + y : t + y + c, l + x : l + x + a]
            std = cv.meanStdDev(patch)[1].ravel()
            channel = int(std.argmax())
            if std[channel] < 7:
                continue
            yield _Part(x, y, channel, cv.extractChannel(patch, channel), patch.copy())


def _image_ok(image):
    return (
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.ndim == 3
        and image.shape[2] == 3
        and image.size > 0
    )


def _corners(image, box):
    """Narrow patches spanning the silhouette; the center can be fully opaque."""
    x, y, r, b = box
    w, h = r - x, b - y
    long, short = max(w, h), min(w, h)
    half = min(16, long // 14)
    inner, outer = min(10, short // 8), min(4, short // 24)
    if half < 4 or outer < 2:
        return []
    corners = []
    for right in (False, True):
        for bottom in (False, True):
            side = bottom if w >= h else right
            a, c = (-inner, outer) if side else (-outer, inner)
            dx, dy, u, v = (-half, a, half, c) if w >= h else (a, -half, c, half)
            i, j = (r if right else x), (b if bottom else y)
            if i + dx < 0 or j + dy < 0 or i + u > image.shape[1] or j + v > image.shape[0]:
                continue
            patch = image[j + dy : j + v, i + dx : i + u]
            if max(cv.meanStdDev(patch)[1].ravel()) >= 12:
                corners.append((i + dx - x, j + dy - y, patch.copy()))
    return corners


def _corner_shift(image, box, bounds, corners):
    """Use absolute color errors to break flat-edge correlation ties across translations."""
    if len(corners) < 3:
        return None
    x, y, _, _ = box
    x0, y0, x1, y1 = bounds
    h, w = image.shape[:2]
    for dx, dy, patch in corners:
        x0, y0 = max(x0, -x - dx), max(y0, -y - dy)
        x1, y1 = min(x1, w - x - dx - patch.shape[1]), min(y1, h - y - dy - patch.shape[0])
    if x1 - x0 < 6 or y1 - y0 < 6:
        return None
    errors = []
    for dx, dy, patch in corners:
        i, j = x + dx, y + dy
        window = image[j + y0 : j + y1 + patch.shape[0], i + x0 : i + x1 + patch.shape[1]]
        error = cv.matchTemplate(window, patch, cv.TM_SQDIFF)
        errors.append(np.sqrt(np.maximum(error, 0) / patch.size))
    stack = np.sort(np.stack(errors), axis=0)
    cost = stack[:3].mean(axis=0)
    best, _, (i, j), _ = cv.minMaxLoc(cost)
    if best > 17 or stack[2, j, i] > 25:
        return None
    cost[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3] = np.inf
    if cv.minMaxLoc(cost)[0] - best < 4:
        return None
    return x0 + i, y0 + j


class Tracker:
    """One reference per follow operation. All times are monotonic milliseconds."""

    def __init__(self, image, box, ms, epoch, seq, *, max_gap_ms=250, ttl_ms=3000):
        if not all(isfinite(t) and t > 0 for t in (max_gap_ms, ttl_ms)):
            raise ValueError("positive finite gap and lifetime required")
        self.max_gap_ms = max_gap_ms
        self.ttl_ms = ttl_ms
        self.epoch = epoch
        self.seq = seq
        self.ms = self.started = ms
        self.velocity = None
        self.support = 0
        self.reason = "invalid_reference"
        if (
            not _image_ok(image)
            or not isinstance(box, (list, tuple))
            or len(box) != 4
            or not all(type(n) is int for n in (*box, epoch, seq))
            or epoch < 0
            or seq < 0
            or not isfinite(ms)
            or ms < 0
        ):
            return
        self.shape = image.shape
        H, W = image.shape[:2]
        l, t, r, b = box
        if not (0 <= l < r <= W and 0 <= t < b <= H and min(r - l, b - t) >= 24):
            return
        self.box = tuple(box)
        self.pad = min(3, l, t, W - r, H - b, max(1, min(r - l, b - t) // 24))
        self.parts = list(_parts(image, self.box, self.pad))
        self.corners = _corners(image, self.box)
        self.reason = None if len(self.parts) >= 2 else "insufficient_texture"

    def _fail(self, reason):
        self.reason = reason
        self.support = 0
        return None

    def _search(self, dt):
        l, t, r, b = self.box
        H, W = self.shape[:2]
        w, h = r - l, b - t

        # First displacement needs a wider neighborhood. Later bounds account
        # for elapsed time, velocity and uncertainty in acceleration.
        def bounds(side, axis):
            reach = min(100, ceil(0.60 * side))
            if self.velocity is None:
                span = min(reach, ceil(0.18 * side + dt * 0.26))
                return -span, span
            expected = self.velocity[axis] * dt
            span = ceil(0.16 * side + dt * 0.16)
            return max(-reach, round(expected) - span), min(reach, round(expected) + span)

        x0, x1 = bounds(w, 0)
        y0, y1 = bounds(h, 1)
        return max(x0, self.pad - l), max(y0, self.pad - t), min(x1, W - r - self.pad), min(y1, H - b - self.pad)

    def update(self, image, ms, epoch, seq):
        """Return the current half-open XYXY or permanently invalidate this tracker."""
        if self.reason:
            return None
        if type(epoch) is not int or epoch != self.epoch or type(seq) is not int or seq != self.seq + 1:
            return self._fail("discontinuity")
        if not _image_ok(image) or image.shape != self.shape:
            return self._fail("source_changed")
        dt = ms - self.ms
        if not 0 < dt <= self.max_gap_ms:
            return self._fail("time_gap")
        if ms - self.started >= self.ttl_ms:
            return self._fail("expired")
        x0, y0, x1, y1 = self._search(dt)
        if x1 < x0 or y1 < y0:
            return self._fail("motion")
        shift = _corner_shift(image, self.box, (x0, y0, x1, y1), self.corners)
        if shift:
            return self._accept(*shift, dt, ms, seq, 3)
        l, t, r, b = self.box
        votes = np.zeros((y1 - y0 + 1, x1 - x0 + 1), np.float32)
        scores = []
        for p in self.parts:
            ph, pw = p.template.shape
            x, y = l + p.x, t + p.y
            window = image[y + y0 : y + y1 + ph, x + x0 : x + x1 + pw]
            corr = cv.matchTemplate(cv.extractChannel(window, p.channel), p.template, cv.TM_CCOEFF_NORMED)
            scores.append(corr)
            votes += np.maximum(corr - 0.80, 0) * 5
        _, peak, _, (i, j) = cv.minMaxLoc(votes)
        if peak < 1.5:
            return self._fail("no_consensus")
        # Nearby subpixel rounding effects yield a single peak, distant
        # alternatives with comparable support leave identity unresolved.
        votes[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3] = 0
        if cv.minMaxLoc(votes)[1] >= 0.79 * peak:
            return self._fail("ambiguous")
        dx, dy = x0 + i, y0 + j
        support = []
        for p, score in zip(self.parts, scores, strict=True):
            if score[j, i] < 0.87:
                continue
            ph, pw = p.template.shape
            x, y = l + p.x + dx, t + p.y + dy
            delta = cv.absdiff(image[y : y + ph, x : x + pw], p.patch)
            if max(cv.mean(delta)[:3]) <= 16:
                support.append(p)
        if len(support) < 2 or (
            max(p.x for p in support) - min(p.x for p in support) < 0.36 * (r - l)
            and max(p.y for p in support) - min(p.y for p in support) < 0.36 * (b - t)
        ):
            return self._fail("insufficient_support")
        return self._accept(dx, dy, dt, ms, seq, len(support))

    def _accept(self, dx, dy, dt, ms, seq, support):
        l, t, r, b = self.box
        self.support = support
        self.box = l + dx, t + dy, r + dx, b + dy
        self.velocity = dx / dt, dy / dt
        self.seq, self.ms = seq, ms
        return list(self.box)
