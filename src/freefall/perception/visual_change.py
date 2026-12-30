"""Bounded, causal change localization and sparse screen motion in a single region."""

from collections import deque
import math

import cv2 as cv
import numpy as np


def _mask(a, b, threshold):
    diff = cv.cvtColor(cv.absdiff(a, b), cv.COLOR_BGR2GRAY)
    return cv.resize(diff, (32, 20), interpolation=cv.INTER_AREA) >= threshold


def _boxes(active, rect):
    left, top, right, bottom = rect
    w, h = right - left, bottom - top
    out = []
    for c in cv.findContours(active.astype(np.uint8), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]:
        x, y, dx, dy = cv.boundingRect(c)
        out.append(
            [left + x * w // 32, top + y * h // 20, left + ((x + dx) * w + 31) // 32, top + ((y + dy) * h + 19) // 20]
        )
    return sorted(out)


def _validate(image, ms):
    if (
        not isinstance(image, np.ndarray)
        or image.ndim != 3
        or image.shape[2] != 3
        or image.dtype != np.uint8
        or not image.size
    ):
        raise ValueError("expected nonempty uint8 BGR")
    if not math.isfinite(ms) or ms < 0:
        raise ValueError("expected a nonnegative finite time in ms")


class Changes:
    """Low-level compatibility API. A middle-only tile is a short reversal candidate."""

    def __init__(self, threshold=12, max_gap_ms=100):
        if not 0 < threshold <= 255 or not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("invalid change threshold or frame interval")
        self.history = deque(maxlen=2)
        self.threshold = threshold
        self.max_gap_ms = max_gap_ms
        self.shape = None

    def feed(self, bgr, ms):
        ms = float(ms)
        _validate(bgr, ms)
        if self.history and ms <= self.history[-1][0]:
            raise ValueError("invalid timestamp")
        reset = bgr.shape != self.shape or bool(self.history and ms - self.history[-1][0] > self.max_gap_ms)
        if reset:
            self.history.clear()
            self.shape = bgr.shape
        h, w = bgr.shape[:2]
        thumb = cv.resize(bgr, (160, 100), interpolation=cv.INTER_AREA)
        rect = (0, 0, w, h)
        result = dict(ms=ms, reset=reset, recent=[], middle_only=[], middle_ms=None)
        if self.history:
            prev_ms, prev = self.history[-1]
            last = _mask(prev, thumb, self.threshold)
            result["recent"] = _boxes(last, rect)
            if len(self.history) == 2:
                _, first = self.history[0]
                result["middle_ms"] = prev_ms
                result["middle_only"] = _boxes(
                    _mask(first, prev, self.threshold) & last & ~_mask(first, thumb, self.threshold), rect
                )
        self.history.append((ms, thumb))
        return result


def _motion(a, b, changed, rect, dt):
    """Only compare moving corners. Reject ambiguous directions and poor return matches."""
    grey = cv.cvtColor(a, cv.COLOR_BGR2GRAY)
    current = cv.cvtColor(b, cv.COLOR_BGR2GRAY)
    mask = cv.resize(changed.astype(np.uint8), (160, 100), interpolation=cv.INTER_NEAREST)
    mask = cv.dilate(mask, np.ones((7, 7), np.uint8))
    p = cv.goodFeaturesToTrack(grey, 60, 0.012, 4, mask=mask)
    if p is None or len(p) < 3:
        return None
    options = dict(winSize=(13, 13), maxLevel=2)
    q, ok, err = cv.calcOpticalFlowPyrLK(grey, current, p, None, **options)
    back, rev, _ = cv.calcOpticalFlowPyrLK(current, grey, q, None, **options)
    valid = ((ok & rev).ravel() > 0) & (err.ravel() < 22) & (np.linalg.norm((back - p)[:, 0], axis=1) < 0.75)
    delta = (q - p)[:, 0]
    keep = valid & (np.linalg.norm(delta, axis=1) > 0.22)
    vectors = delta[keep]
    if len(vectors) < 3:
        return None
    center = np.median(vectors, axis=0)
    magnitude = float(np.linalg.norm(center))
    support = int(np.sum(np.linalg.norm(vectors - center, axis=1) < max(0.42, magnitude * 0.45)))
    if magnitude < 0.22 or support < 3 or support / len(vectors) < 0.6:
        return None
    x, y, r, bottom = rect
    vx, vy = center * np.array([(r - x) / 160, (bottom - y) / 100]) * 1000 / dt
    return dict(
        vx=round(float(vx), 2), vy=round(float(vy), 2), support=support, candidates=len(vectors), span_ms=round(dt, 3)
    )
