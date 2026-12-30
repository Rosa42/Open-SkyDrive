"""Bounded retrieval of new local textures from one uninterrupted observation stream."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field
from itertools import pairwise
from math import isfinite

import cv2 as cv
import numpy as np

from .visual_change import _validate

_TTL_MS = 15_000
_FEEDBACK_MS = 2_000
_CONTEXT_MS = 900
_PATCH = 21
_MIN_PAIRS = 5


@dataclass
class _Frame:
    seq: int
    ms: float
    points: np.ndarray
    descriptors: np.ndarray


@dataclass
class _Clip:
    key: object
    first_seq: int
    first_ms: float
    ms: float
    samples: deque = field(default_factory=lambda: deque(maxlen=10))
    matches: dict = field(default_factory=dict)
    blocked: str = ""
    label: str = ""


@dataclass
class _Hit:
    seq: int
    source: int
    votes: int
    center: np.ndarray
    shift: np.ndarray
    box: tuple


def _geometry(matcher, current, past):
    """Independent descriptor pairs must support one local translation."""
    pairs = [
        (a.queryIdx, a.trainIdx)
        for a, b in matcher.knnMatch(current.descriptors, past.descriptors, k=2)
        if a.distance < 58 and a.distance < 0.8 * b.distance
    ]
    if len(pairs) < _MIN_PAIRS:
        return None
    ix, iy = np.array(pairs).T
    p, q = current.points[ix], past.points[iy]
    delta = p - q
    local = (np.max(np.abs(delta[:, None] - delta[None, :]), axis=2) <= 3) & (
        np.max(np.abs(p[:, None] - p[None, :]), axis=2) < 3.5 * _PATCH
    )
    sizes = local.sum(axis=1)
    if sizes.max() < _MIN_PAIRS:
        return None
    best = local[sizes.argmax()]
    if np.any((sizes >= _MIN_PAIRS) & ~(local[:, best].any(axis=1))):
        return None
    indices = np.flatnonzero(best)
    positions = indices[np.unique(iy[best], return_index=True)[1]]
    points = p[positions]
    if len(points) < _MIN_PAIRS or max(np.ptp(points, axis=0)) < _PATCH / 2:
        return None
    if cv.contourArea(cv.convexHull(points)) < 12:
        return None
    bounds = (*points.min(axis=0), *(points.max(axis=0) + 1))
    return _Hit(current.seq, past.seq, len(points), points.mean(axis=0), np.median(delta[positions], axis=0), bounds)


def _consistent(before, now):
    return (
        now.seq == before.seq + 1
        and now.source == before.source + 1
        and min(now.votes, before.votes) >= _MIN_PAIRS
        and np.max(abs(now.center - before.center)) < 4 * _PATCH
        and np.max(abs(now.shift - before.shift)) < _PATCH
    )


def _view(image, exclusions):
    H, W = image.shape[:2]
    scale = min(1, 640 / max(W, H))
    w, h = max(1, round(W * scale)), max(1, round(H * scale))
    valid = np.full((h, w), 255, np.uint8)
    for item in exclusions:
        rect = item.get("box") if isinstance(item, dict) else item
        if not isinstance(rect, (list, tuple)) or len(rect) != 4 or any(type(v) is not int for v in rect):
            raise ValueError("expected integer XYXY exclusions")
        x, y, r, b = rect
        if not (0 <= x < r <= W and 0 <= y < b <= H):
            raise ValueError("exclusion outside frame")
        # Keep the entire rotated descriptor and its blur support out of the
        # source box, plus a halo relative to the object's size.
        m = _PATCH + round(0.75 * min(r - x, b - y) * scale)
        valid[max(0, y * h // H - m) : (b * h + H - 1) // H + m, max(0, x * w // W - m) : (r * w + W - 1) // W + m] = 0
    gray = cv.resize(cv.cvtColor(image, cv.COLOR_BGR2GRAY), (w, h), interpolation=cv.INTER_AREA)
    return gray, valid


class EventNovelty:
    """Pass every frame and all current OCR, control and cue exclusions.

    Only the caller can verify a feedback caption. Call teach exactly for
    that uniquely attributed, ended event. No guessed class is fed back.
    The instance holds no state across resets, capture gaps or epoch changes.
    """

    def __init__(self, *, capacity=12, max_gap_ms=350):
        if type(capacity) is not int or not 1 <= capacity <= 64 or not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("invalid capacity or frame gap")
        self.capacity = capacity
        self.max_gap = max_gap_ms
        self._orb = cv.ORB_create(
            nfeatures=420,
            nlevels=1,
            edgeThreshold=_PATCH,
            patchSize=_PATCH,
            fastThreshold=8,
            scoreType=cv.ORB_FAST_SCORE,
        )
        self._matcher = cv.BFMatcher(cv.NORM_HAMMING)
        self.reset()

    def reset(self):
        self._stream = self._legend = None
        self._active = {}
        self._ended = OrderedDict()
        self._examples = OrderedDict()
        self._idle = deque(maxlen=3)
        self._base = None

    def _store(self, table, clip):
        table[clip.key] = clip
        if len(table) > self.capacity:
            table.popitem(last=False)

    def teach(self, key, label):
        """Accept a verified label once, only for a finished, uninterrupted singleton."""
        clip = self._ended.get(key)
        if (
            not clip
            or clip.blocked
            or key in self._active
            or len(self._active) > 1
            or len(clip.samples) < 2
            or self._ms - clip.ms > _FEEDBACK_MS
            or not isinstance(label, str)
            or not label.strip()
        ):
            return False
        if not any(b.seq == a.seq + 1 for a, b in pairwise(clip.samples)):
            return False
        clip.label = label.strip()
        clip.matches.clear()
        self._store(self._examples, self._ended.pop(key))
        return True

    def _features(self, gray, valid, seq, ms):
        keys, desc = self._orb.detectAndCompute(gray, valid)
        if not keys:
            return None
        # FAST can return arbitrarily many ties at the requested cutoff.
        if len(keys) > 512:
            strongest = np.argsort([-key.response for key in keys], kind="stable")[:512]
            keys = [keys[i] for i in strongest]
            desc = desc[strongest]
        points = np.array([k.pt for k in keys], np.int32)
        if self._base is not None:
            ref, mask, db = self._base
            # Changes revealed only by removing an exclusion are unobservable.
            changed = cv.dilate(cv.absdiff(gray, ref), None, iterations=3)
            x, y = points.T
            keep = (mask[y, x] != 0) & (changed[y, x] >= 14)
            points, desc = points[keep], desc[keep]
            # Background matches are vetoes. Remove them after each reference
            # instead of comparing every point against the whole history.
            for prior in db:
                if len(desc) < _MIN_PAIRS:
                    return None
                fresh = np.array([m.distance > 28 for m in self._matcher.match(desc, prior)])
                points, desc = points[fresh], desc[fresh]
            if len(points) < _MIN_PAIRS:
                return None
            points, desc = points[:140], desc[:140]
        return _Frame(seq, ms, points, desc)

    def update(self, image, *, ms, epoch, seq, active, excluded=(), stream=None, reset=None, legend=None):
        """Return one diagnostic per live ID. A score is support, not a probability."""
        _validate(image, ms)
        if type(seq) is not int or seq < 0:
            raise ValueError("expected nonnegative sequence")
        anchors = dict(active) if isinstance(active, dict) else dict.fromkeys(active)
        if len(anchors) > 32 or any(type(k) not in (int, str) for k in anchors):
            raise ValueError("expected at most 32 integer or string IDs")
        view, valid = _view(image, [*excluded, *(a for a in anchors.values() if a is not None)])
        surface = (epoch, image.shape, stream)
        if (
            reset
            or surface != self._stream
            or seq != self._seq + 1
            or not 0 < ms - self._ms <= self.max_gap
            or (legend is not None and self._legend and legend != self._legend)
        ):
            self.reset()
        self._stream, self._seq, self._ms = surface, seq, ms
        if legend is not None:
            self._legend = legend
        for table, ttl in ((self._ended, _FEEDBACK_MS), (self._examples, _TTL_MS)):
            for key in list(table):
                if ms - table[key].ms > ttl:
                    del table[key]
        for k, clip in self._active.items():
            if k not in anchors:
                self._store(self._ended, clip)
        if not anchors:
            if self._active:
                self._idle.clear()
            self._active = {}
            self._base = None
            sample = self._features(view, valid, seq, ms)
            self._idle.append((ms, view, valid, sample))
            return {}
        if not self._active:
            history = [r for r in self._idle if ms - r[0] <= _CONTEXT_MS]
            if len(history) >= 2:
                db = [r[3].descriptors for r in reversed(history) if r[3] is not None]
                self._base = (history[-1][1], np.minimum.reduce([r[2] for r in history]), db)
            self._idle.clear()
        live = {}
        for key in anchors:
            clip = self._active.get(key) or _Clip(key, seq, ms, ms)
            if len(anchors) > 1:
                clip.blocked = "concurrent"
            elif self._base is None or (self._active and key not in self._active):
                clip.blocked = "no_baseline"
            elif key in self._ended or key in self._examples or legend == ():
                clip.blocked = "conflict"
            elif ms - clip.first_ms > _FEEDBACK_MS:
                clip.blocked = "expired"
            clip.ms = ms
            live[key] = clip
        self._active = live
        return {key: self._query(clip, view, valid) for key, clip in live.items()}

    def _query(self, clip, gray, valid):
        proof = dict(
            epoch=self._stream[0],
            seq=self._seq,
            ms=self._ms,
            first_seq=clip.first_seq,
            first_ms=clip.first_ms,
            steps=len(clip.samples),
            last_texture_seq=clip.samples[-1].seq if clip.samples else None,
            boxes=[],
            support=0,
            reason=clip.blocked or "no_texture",
        )
        row = dict(id=clip.key, label=None, score=0.0, evidence=proof)
        if clip.blocked:
            return row
        sample = self._features(gray, valid, self._seq, self._ms)
        if sample is None:
            clip.matches.clear()
            return row
        clip.samples.append(sample)
        proof.update(
            steps=len(clip.samples), last_texture_seq=sample.seq, points=len(sample.points), reason="no_examples"
        )
        previous, clip.matches = clip.matches, {}
        ranking = {}
        for example in self._examples.values():
            proof["reason"] = "weak"
            matches = [hit for old in example.samples if (hit := _geometry(self._matcher, sample, old)) is not None]
            if not matches:
                continue
            clip.matches[example.key] = matches
            for hit in matches:
                for earlier in previous.get(example.key, ()):
                    if not _consistent(earlier, hit):
                        continue
                    score = hit.votes + earlier.votes
                    if example.label not in ranking or score > ranking[example.label][0]:
                        ranking[example.label] = (score, example.key, earlier, hit)
        if not ranking:
            return row
        label = max(ranking, key=lambda name: ranking[name][0])
        votes, ident, before, now = ranking[label]
        H, W = self._stream[1][:2]
        h, w = gray.shape
        boxes = [
            [int(l * W // w), int(t * H // h), int((r * W + w - 1) // w), int((b * H + h - 1) // h)]
            for l, t, r, b in (before.box, now.box)
        ]
        row["score"] = round(votes / (votes + 10), 4)
        proof.update(
            support=2,
            example_id=ident,
            boxes=boxes,
            votes=[before.votes, now.votes],
            example_seqs=[before.source, now.source],
            reason="ambiguous",
        )
        if len(ranking) == 1:
            row["label"] = label
            proof["reason"] = "matched"
        return row
