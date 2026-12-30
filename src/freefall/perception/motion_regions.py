"""Short, causal evidence from independently moving flat regions.

The caller owns cue identities, teaching, label competition and permissions.
The public samples contain only shape measurements and displacements.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import isfinite

import cv2 as cv
import numpy as np

from .visual_change import _validate

_MAX_SIDE = 1280
_MAX_REGIONS = 192
_MAX_TRACKS = 32


@dataclass(frozen=True)
class MotionSample:
    """One or two consecutive intervals, including intervals without support."""

    tracks: tuple

    @property
    def steps(self):
        return len(self.tracks) + 1

    @property
    def counts(self):
        return tuple(map(len, self.tracks))


def _regions(image, excluded):
    """Measure homogeneous interiors, rejecting whole regions touched by UI."""
    height, width = image.shape[:2]
    scale = min(1, _MAX_SIDE / max(height, width))
    if scale < 1:
        image = cv.resize(image, (max(1, round(width * scale)), max(1, round(height * scale))),
                          interpolation=cv.INTER_AREA)
    h, w = image.shape[:2]
    ignored = np.zeros((h, w), np.uint8)
    for item in excluded:
        box = item.get("box") if isinstance(item, dict) else item
        if not isinstance(box, (tuple, list)) or len(box) != 4 or any(type(v) is not int for v in box):
            raise ValueError("expected integer XYXY exclusions")
        l, t, r, b = box
        if not (0 <= l < r <= width and 0 <= t < b <= height):
            raise ValueError("exclusion outside frame")
        ignored[max(0, t * h // height - 2):(b * h + height - 1) // height + 2,
                max(0, l * w // width - 2):(r * w + width - 1) // width + 2] = 255

    spread = cv.morphologyEx(image, cv.MORPH_GRADIENT, None)
    quiet = cv.inRange(spread, (0, 0, 0), (14, 14, 14))
    contours, hierarchy = cv.findContours(quiet, cv.RETR_CCOMP, cv.CHAIN_APPROX_SIMPLE)
    if hierarchy is None:
        return np.empty((0, 9), np.float32)
    # Bound work without choosing the first N pieces in scan order.
    if len(contours) > 16 * _MAX_REGIONS:
        return None
    rows = []
    for i, (_, _, child, parent) in enumerate(hierarchy[0].tolist()):
        if parent >= 0:
            continue
        contour = contours[i]
        x, y, u, v = cv.boundingRect(contour)
        if min(x, y) <= 0 or x + u >= w or y + v >= h or min(u, v) < 3 or u * v > 0.3 * h * w:
            continue
        if cv.countNonZero(ignored[y:y + v, x:x + u]):
            continue
        # Recover the pixel area and centre within this component only. Include
        # holes in the contour fill so nested regions cannot colour its mean.
        if child < 0 and cv.contourArea(contour) == (u - 1) * (v - 1):
            pixels = u * v
            center = (x + (u - 1) / 2, y + (v - 1) / 2)
            mask = None
        else:
            parts = [contour]
            while child >= 0:
                parts.append(contours[child])
                child = int(hierarchy[0, child, 0])
            mask = np.zeros((v, u), np.uint8)
            cv.drawContours(mask, parts, -1, 255, -1, offset=(-x, -y))
            moments = cv.moments(mask, binaryImage=True)
            pixels = moments["m00"]
            if pixels < 9:
                continue
            center = (x + moments["m10"] / pixels, y + moments["m01"] / pixels)
        mean, std = cv.meanStdDev(image[y:y + v, x:x + u], mask=mask)
        if std.max() > 10:
            continue
        length = cv.arcLength(contour, True)
        complexity = (length + 4) ** 2 / (4 * np.pi * pixels)
        rows.append((*center, *mean.ravel(), u, v, pixels ** 0.5, complexity))
        if len(rows) > _MAX_REGIONS:
            return None
    return np.asarray(rows, np.float32).reshape(-1, 9)


def _distance(a, b):
    """Pairwise RMS without allocating an N x M x channels tensor."""
    aa = np.sum(a * a, axis=1)[:, None]
    bb = np.sum(b * b, axis=1)
    return np.sqrt(np.maximum(0, (aa + bb - 2 * (a @ b.T)) / a.shape[1]))


def _differences(a, b):
    return _distance(a[:, 2:5], b[:, 2:5]), _distance(np.log(a[:, 5:]), np.log(b[:, 5:]))


def _novel(current, history):
    if not len(history) or not len(current):
        return current
    tint, shape = _differences(current, history)
    similar = (tint < 18) & (shape < 0.25)
    near = _distance(current[:, :2], history[:, :2]) * 2 ** 0.5 < current[:, None, 7] + history[:, 7]
    # Reject both local continuations and motifs repeatedly seen elsewhere.
    return current[~(similar & near).any(axis=1) & (similar.sum(axis=1) < 3)]


def _drift(previous, current):
    if min(len(previous), len(current)) < 3:
        return None
    tint, shape = _differences(current, previous)
    compatible = (tint < 18) & (shape < 0.25)
    distance = np.where(compatible, _distance(current[:, :2], previous[:, :2]), np.inf)
    valid = compatible.any(axis=1)
    moves = current[valid, :2] - previous[distance[valid].argmin(axis=1), :2]
    modes = Counter(map(tuple, np.round(moves / 4))).most_common(2)
    if not modes or modes[0][1] < 3 or (len(modes) == 2 and modes[0][1] == modes[1][1]):
        return None
    return np.asarray(modes[0][0]) * 4


def _tracks(a, b, drift):
    if not len(a) or not len(b):
        return ()
    tint, shape = _differences(b, a)
    displacement = b[:, None, :2] - a[None, :, :2]
    distance = np.linalg.norm(displacement, axis=2)
    scale = np.sqrt(a[None, :, 7] * b[:, None, 7])
    cost = (distance / (scale + 20)) ** 2 + (shape / 0.4) ** 2 + (tint / 25) ** 2
    # Require unique mutual nearest neighbours. Ambiguity is not evidence.
    row = cost.argmin(axis=1)
    col = cost.argmin(axis=0)
    result = []
    for j, i in enumerate(row):
        score = cost[j, i]
        if col[i] != j or score > 2:
            continue
        if (cost[:, i] <= score + 1e-5).sum() != 1 or (cost[j] <= score + 1e-5).sum() != 1:
            continue
        move = displacement[j, i]
        if distance[j, i] < 2 or (drift is not None and np.linalg.norm(move - drift) < 2):
            continue
        geometry = (a[i, 5:] + b[j, 5:]) / 2
        result.append(tuple(map(float, (*geometry, *move))))
        if len(result) > _MAX_TRACKS:
            return ()
    return tuple(result)


class MotionRegions:
    """Observe three quiet predecessors, then at most three isolated cue frames.

    Call on every frame, with the same active IDs, exclusions and boundaries as
    the surrounding perception stream. No ended or partially lost cue resumes.
    """

    def __init__(self, *, max_gap_ms=350):
        if not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("invalid frame gap")
        self.max_gap = max_gap_ms
        self.reset()

    def reset(self):
        self._surface = self._window = None
        self._history = deque(maxlen=3)

    def update(self, image, *, seq, ms, epoch, active, excluded=(), stream=None, reset=None):
        _validate(image, ms)
        if type(seq) is not int or seq < 0:
            raise ValueError("invalid frame sequence")
        surface = (stream, epoch, image.shape)
        if reset or surface != self._surface or seq != self._seq + 1 or not 0 < ms - self._ms <= self.max_gap:
            self.reset()
        self._surface, self._seq, self._ms = surface, seq, ms
        ids = dict(active) if isinstance(active, dict) else dict.fromkeys(active)
        if not ids:
            self._window = None
            current = _regions(image, excluded)
            if current is None:
                self._history.clear()
            else:
                self._history.append(current)
            return {}
        if len(ids) != 1 or (self._window is None and len(self._history) < 3):
            self._window = None
            self._history.clear()
            return {}
        key, anchor = next(iter(ids.items()))
        if self._window is not None and self._window[0] != key:
            self._window = None
            return {}
        current = _regions(image, excluded if anchor is None else [*excluded, anchor])
        if current is None:
            self._history.clear()
            self._window = None
            return {}
        if self._window is None:
            background = np.vstack(self._history)
            self._history.clear()
            self._window = (key, background, current, _novel(current, background), ())
            return {}
        _, background, last, previous, tracks = self._window
        visible = _novel(current, background)
        tracks += (_tracks(previous, visible, _drift(last, current)),)
        self._window = (key, background, current, visible, tracks) if len(tracks) < 2 else None
        return {key: MotionSample(tracks)}


def _match(query, reference, *, reverse=False):
    a = np.array([track for interval in query.tracks for track in interval])
    b = np.array([track for interval in reference.tracks for track in interval])
    if not len(a) or not len(b):
        return 0.0, 0, 0, False
    shape = _distance(np.log(a[:, :4]), np.log(b[:, :4]))
    ma, mb = a[:, 4:], b[:, 4:]
    direction = (ma @ mb.T) / (np.linalg.norm(ma, axis=1)[:, None] * np.linalg.norm(mb, axis=1))
    similarity = np.exp(-0.5 * (shape / 0.35) ** 2) * (1 + (-direction if reverse else direction)) / 2
    np.clip(similarity, 0, 1, out=similarity)
    total, pairs = 0.0, 0
    coverage = set()
    for _ in range(min(similarity.shape)):
        i, j = np.unravel_index(similarity.argmax(), similarity.shape)
        value = float(similarity[i, j])
        if value <= 0:
            break
        total += value
        if value >= 0.5:
            pairs += 1
            coverage.add((i >= query.counts[0], j >= reference.counts[0]))
        similarity[i, :] = 0
        similarity[:, j] = 0
    independent = any((not i, not j) in coverage for i, j in coverage)
    ordered = (False, False) in coverage and (True, True) in coverage
    return 2 * total / (len(a) + len(b)), pairs, int(bool(coverage)) + int(independent), ordered


def compare(query, reference):
    """Return one-to-one shape/direction agreement, never a class or action.

    A pair contributes to coverage at similarity >= 0.5. Two intervals require
    support on distinct transitions of both clips. Ordered support additionally
    requires that both aligned transitions were matched. Reversing the reference
    negates every displacement, as the aggregate score is order independent.
    """
    score, pairs, intervals, ordered = _match(query, reference)
    return dict(score=score, pairs=pairs, intervals=intervals, ordered=ordered,
                reverse_score=_match(query, reference, reverse=True)[0],
                complete=query.steps == reference.steps == 3)
