"""Causal, category-free association of half-open source-pixel XYXY proposals."""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import math

import cv2 as cv
import numpy as np

from .visual_change import _validate


@dataclass
class _Track:
    id: int
    box: tuple[int, int, int, int]
    patch: np.ndarray
    ms: float
    dx: float = 0.0  # measured displacement over dt milliseconds
    dy: float = 0.0
    dt: float = 1.0
    misses: int = 0
    moving: bool = False


def _validate_boxes(boxes, width, height):
    result = []
    for box in boxes:
        if (
            not isinstance(box, (tuple, list))
            or len(box) != 4
            or any(isinstance(v, bool) or not isinstance(v, (int, np.integer)) for v in box)
        ):
            raise ValueError("expected four integer XYXY coordinates")
        x, y, r, b = map(int, box)
        if not (0 <= x < r <= width and 0 <= y < b <= height):
            raise ValueError("empty or out-of-bounds box")
        result.append((x, y, r, b))
    return result


def _costs(old, boxes, patches, ms):
    """Rows are observations, columns are predicted tracks. Ineligible pairs cost infinity."""
    prev = np.asarray([t.box for t in old], np.float32)
    curr = np.asarray(boxes, np.float32)
    size = prev[:, 2:] - prev[:, :2]
    extent = curr[:, 2:] - curr[:, :2]
    # At most two consecutive misses can be recovered. Limit extrapolation
    # accordingly, including when timestamps of two frames nearly coincide.
    steps = np.asarray([min(3.0, (ms - t.ms) / max(1.0, t.dt)) for t in old], np.float32)
    shift = np.asarray([(t.dx, t.dy) for t in old], np.float32) * steps[:, None]
    predicted = prev[:, :2] + size * 0.5 + shift
    offset = np.abs((curr[:, :2] + extent * 0.5)[:, None] - predicted)
    distance = (offset / np.maximum(12, size)).max(axis=2)
    scale = np.abs(np.log(extent[:, None] / size)).max(axis=2)

    # L2 on tiny unnormalized patches retains contrast even for flat regions.
    # Matrix multiplication avoids allocating a [detections, tracks, features] array.
    a = np.stack(patches).astype(np.float32)
    b = np.stack([t.patch for t in old]).astype(np.float32)
    sq = (a * a).sum(axis=1)[:, None] + (b * b).sum(axis=1) - 2 * cv.gemm(a, b, 1, None, 0, flags=cv.GEMM_2_T)
    appearance = np.sqrt(np.maximum(sq, 0) / a.shape[1]) / 255
    cost = 0.6 * distance + 0.45 * scale + 2 * appearance
    cost[(distance > 1.5) | (scale > 0.6) | (appearance > 0.32) | (cost > 1.0)] = np.inf
    return cost


def _matches(cost):
    """Use reciprocal unique minima. Near-ties get no inherited identity."""
    best_old, best_new = cost.argmin(axis=1), cost.argmin(axis=0)
    row_second = np.partition(cost, 1, axis=1)[:, 1] if cost.shape[1] > 1 else None
    col_second = np.partition(cost, 1, axis=0)[1] if cost.shape[0] > 1 else None
    matches, uncertain = {}, set()
    for i, j in enumerate(best_old):
        value = cost[i, j]
        if not np.isfinite(value):
            continue
        if (
            best_new[j] != i
            or (row_second is not None and row_second[i] - value < 0.08)
            or (col_second is not None and col_second[j] - value < 0.08)
        ):
            uncertain.add(i)
        else:
            matches[i] = int(j)
    return matches, uncertain


class RegionTracker:
    """One writer per source, independent of the proposal generator.

    Up to 128 proposals in input priority order. IDs remain unique across resets.
    An ambiguous observation gets an ephemeral ID, never a previous object's label.
    Absence is evidence of a missed detection, not proof of physical disappearance.
    """

    LIMIT = 128

    def __init__(self, max_gap_ms=120):
        if not math.isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("expected a positive finite frame interval")
        self.max_gap_ms = max_gap_ms
        self._tracks: list[_Track] = []
        self._next_id = 1
        self._epoch = self._seq = -1
        self._ms = -1.0
        self._shape = None

    def update(self, image, boxes, *, ms, seq, epoch):
        ms = float(ms)
        _validate(image, ms)
        if type(epoch) is not int or type(seq) is not int or epoch < 0 or seq < 0 or epoch < self._epoch:
            raise ValueError("invalid source epoch or sequence")
        if epoch == self._epoch and (seq <= self._seq or ms <= self._ms):
            raise ValueError("sequence and time must both increase within an epoch")
        if not isinstance(boxes, (list, tuple)):
            raise ValueError("expected a sequence of boxes")
        observed = _validate_boxes(boxes[: self.LIMIT], image.shape[1], image.shape[0])
        reason = None
        if epoch != self._epoch:
            reason = "initial" if self._epoch < 0 else "epoch"
        elif image.shape != self._shape:
            reason = "resize"
        elif seq != self._seq + 1:
            reason = "missing_frame"
        elif ms - self._ms > self.max_gap_ms:
            reason = "time_gap"

        events, visible, active = [], [], []
        old = []
        if not reason:
            for t in self._tracks:
                if ms - t.ms <= self.max_gap_ms:
                    old.append(t)
                else:
                    events.append(dict(kind="disappeared", id=t.id))
        patches = [cv.resize(image[y:b, x:r], (6, 6), interpolation=cv.INTER_LINEAR).ravel() for x, y, r, b in observed]
        matches, uncertain = _matches(_costs(old, observed, patches, ms)) if old and observed else ({}, set())
        counts = Counter(observed)

        for i, (box, patch) in enumerate(zip(observed, patches)):
            if i in matches:
                t = old[matches[i]]
                dx = (box[0] + box[2] - t.box[0] - t.box[2]) / 2
                dy = (box[1] + box[3] - t.box[1] - t.box[3]) / 2
                dt = ms - t.ms
                moving = max(abs(dx), abs(dy)) >= 1
                status = "reappeared" if t.misses else "moved" if moving else "tracked"
                if t.misses or moving != t.moving:
                    events.append(dict(kind=status if moving or t.misses else "stopped", id=t.id))
                t = _Track(t.id, box, patch, ms, dx, dy, dt, moving=moving)
            else:
                t = _Track(self._next_id, box, patch, ms)
                self._next_id += 1
                status = "ambiguous" if i in uncertain or counts[box] > 1 else "appeared"
                events.append(dict(kind=status, id=t.id))
            if status != "ambiguous":
                active.append(t)
            visible.append(dict(id=t.id, index=i, box=list(box), status=status))

        used = set(matches.values())
        for j, t in enumerate(old):
            if j in used:
                continue
            if t.misses >= 2 or len(active) >= self.LIMIT:
                events.append(dict(kind="disappeared", id=t.id))
                continue
            if not t.misses:
                events.append(dict(kind="missing", id=t.id))
            t.misses += 1
            active.append(t)

        self._tracks = active
        self._epoch, self._seq, self._ms, self._shape = epoch, seq, ms, image.shape
        return dict(
            tracks=visible, events=events, reset=reason is not None, reason=reason, dropped=len(boxes) - len(observed)
        )
