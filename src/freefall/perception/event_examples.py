"""Session-local retrieval from visible motion. No action dispatch or persistent templates."""

from __future__ import annotations

from collections import OrderedDict, deque
from dataclasses import dataclass, field, replace
from math import hypot, isfinite

import cv2 as cv
import numpy as np

from .visual_change import _validate

_MAX_EXAMPLE_AGE_MS = 15_000


def _max_channel(image):
    b, g, r = cv.split(image)
    return cv.max(cv.max(b, g), r)


def _thumbnail(image, boxes):
    H, W = image.shape[:2]
    scale = min(1, 320 / max(W, H))
    w, h = max(1, round(W * scale)), max(1, round(H * scale))
    view = cv.resize(image, (w, h), interpolation=cv.INTER_AREA)
    valid = np.full((h, w), 255, np.uint8)
    for obj in boxes:
        box = obj.get("box") if isinstance(obj, dict) else obj
        if not isinstance(box, (list, tuple)) or len(box) != 4 or any(type(n) is not int for n in box):
            raise ValueError("expected integer XYXY exclusions")
        l, t, r, b = box
        if not (0 <= l < r <= W and 0 <= t < b <= H):
            raise ValueError("exclusion outside frame")
        valid[max(0, t * h // H - 2) : (b * h + H - 1) // H + 2, max(0, l * w // W - 2) : (r * w + W - 1) // W + 2] = 0
    blurred = cv.GaussianBlur(view, (3, 3), 0)
    return cv.bitwise_and(blurred, blurred, mask=valid), valid


def _scroll(before, after, changed):
    """Accept a translation only with coherent tracks spread across the image."""
    h, w = changed.shape
    if min(w, h) < 24 or cv.countNonZero(changed) < 50:
        return (0, 0)
    a = cv.cvtColor(before, cv.COLOR_BGR2GRAY)
    b = cv.cvtColor(after, cv.COLOR_BGR2GRAY)
    points = cv.goodFeaturesToTrack(a, 80, 0.02, 5, mask=changed)
    if points is None or len(points) < 7:
        return (0, 0)
    dest, ok, err = cv.calcOpticalFlowPyrLK(a, b, points, None, winSize=(11, 11), maxLevel=2)
    good = (ok.ravel() != 0) & (err.ravel() < 16)
    p, q = points[good, 0], dest[good, 0]
    if len(p) < 7:
        return (0, 0)
    delta = q - p
    # The mode can survive stationary overlays that would bias a global mean.
    dist = np.max(np.abs(delta[:, None] - delta[None, :]), axis=2)
    support = dist < 1.2
    agree = support[np.argmax(support.sum(axis=1))]
    if agree.sum() < max(7, 0.4 * len(delta)) or max(np.ptp(p[agree], axis=0) / [w, h]) < 0.45:
        return (0, 0)
    return tuple(round(float(v)) for v in np.median(delta[agree], axis=0))


def _unit(array):
    return cv.normalize(array.astype(np.float32), None).reshape(-1)


def _descriptor(before, after, mask):
    # All spatial appearance and time derivatives are gated by actual change.
    # Signed differences retain direction when a silhouette is translating.
    def small(array):
        return _unit(cv.resize(cv.bitwise_and(array, array, mask=mask), (9, 9), interpolation=cv.INTER_AREA))

    delta = cv.subtract(after, before, dtype=cv.CV_32F)
    gradient = cv.morphologyEx(cv.max(before, after), cv.MORPH_GRADIENT, None)
    shape = _unit(cv.resize(mask, (9, 9), interpolation=cv.INTER_AREA))
    h, w = mask.shape
    aspect = _unit(np.array([w, h]))
    return _unit(
        np.concatenate([small(delta), 0.65 * shape, 0.55 * small(gradient), 0.4 * small(after), 0.65 * aspect])
    )


def _motions(previous, current, size):
    before, old_valid = previous
    after, valid = current
    valid = cv.bitwise_and(old_valid, valid)
    h, w = valid.shape
    W, H = size
    difference = _max_channel(cv.absdiff(before, after))
    mask = cv.bitwise_and(cv.compare(difference, 14, cv.CMP_GT), valid)
    dx, dy = _scroll(before, after, mask)
    if dx or dy:
        # Keep only changes explained by neither a stationary nor a scrolling
        # background. A one-pixel envelope tolerates subpixel resampling.
        transform = np.float32([[1, 0, dx], [0, 1, dy]])
        warped = cv.warpAffine(before, transform, (w, h))
        allowed = cv.warpAffine(valid, transform, (w, h))
        lower = cv.subtract(cv.erode(warped, None), after)
        upper = cv.subtract(after, cv.dilate(warped, None))
        residual = cv.compare(_max_channel(cv.max(lower, upper)), 14, cv.CMP_GT)
        mask = cv.bitwise_and(mask, residual, mask=cv.erode(allowed, None))
    n = cv.countNonZero(mask)
    shift = [round(dx * W / w), round(dy * H / h)]
    if n < 12 or n > 0.32 * cv.countNonZero(valid):
        return [], shift
    radius = min(12, max(3, round(0.055 * min(w, h))))
    joined = cv.dilate(mask, np.ones((2 * radius + 1,) * 2, np.uint8))
    count, labels, stats, _ = cv.connectedComponentsWithStats(joined)
    result = []
    for i in np.argsort(-stats[1:, cv.CC_STAT_AREA])[:12] + 1:
        x, y, a, b, _ = stats[i].tolist()
        sl = np.s_[y : y + b, x : x + a]
        local = cv.bitwise_and(mask[sl], cv.compare(labels[sl], int(i), cv.CMP_EQ))
        l, t, r, d = cv.boundingRect(local)
        pixels = cv.countNonZero(local)
        if min(r, d) < 3 or pixels < 12 or r * d > 0.30 * w * h or pixels < 0.045 * r * d:
            continue
        # A sweeping line or blinking rail can dominate the largest motions
        # across unrelated events. Do not let it cast even a partial vote.
        if (r * 2 >= w and r >= 12 * d) or (d * 2 >= h and d >= 12 * r):
            continue
        x, y = x + l, y + t
        patch = np.s_[y : y + d, x : x + r]
        feature = _descriptor(before[patch], after[patch], local[t : t + d, l : l + r])
        box = [x * W // w, y * H // h, ((x + r) * W + w - 1) // w, ((y + d) * H + h - 1) // h]
        result.append((pixels, box, feature))
    return sorted(result, key=lambda item: -item[0]), shift


def _owner(box, anchors):
    """Only a spatially separable signal can claim a simultaneous observation."""
    if len(anchors) == 1:
        return next(iter(anchors))
    if not all(anchors.values()):
        return None
    x, y, r, b = box
    distances = []
    for key, (l, t, u, v) in anchors.items():
        distances.append((hypot(l + u - x - r, t + v - y - b), key))
    distances.sort(key=lambda p: p[0])
    return distances[0][1] if distances[0][0] < 0.8 * distances[1][0] else None


@dataclass
class _Clip:
    key: object
    first_seq: int
    first_ms: float
    seq: int = 0
    ms: float = 0
    samples: deque = field(default_factory=lambda: deque(maxlen=10))
    shift: list = field(default_factory=list)
    legend: tuple | None = None
    invalid: bool = False


@dataclass(frozen=True)
class _Example:
    key: object
    label: str
    ms: float
    features: np.ndarray
    legend: tuple | None
    locations: tuple


@dataclass
class _Suspended:
    legend: tuple
    histogram: np.ndarray
    deadline: float
    examples: list
    verified: bool = False


def _neighbors(a, b):
    # Both boxes describe differences between adjacent frames. Permit a
    # small gap between thin contours, relative to local object scale.
    for i in (0, 1):
        gap = max(a[i], b[i]) - min(a[i + 2], b[i + 2])
        if 2 * gap > min(a[i + 2] - a[i], b[i + 2] - b[i]):
            return False
    return True


def _linked(query, example, similarity, offset):
    """Can two adjacent votes refer to the same patch on *each* side?

    Never find a different winner after this check. A successful spatial
    test is necessary but cannot establish the object's semantic role.
    """
    previous = None
    for i in range(max(0, -offset), min(len(query.samples), len(example.locations) - offset)):
        j = i + offset
        pair = similarity[i, :, j, :]
        winners = np.argwhere(pair == pair.max())
        if len(winners) != 1 or pair.max() < 0.84:
            previous = None
            continue
        u, v = winners[0]
        seq, _, boxes = query.samples[i]
        old_seq, old_boxes = example.locations[j]
        current = seq, old_seq, boxes[u], old_boxes[v]
        if (
            previous
            and seq == previous[0] + 1
            and old_seq == previous[1] + 1
            and _neighbors(previous[2], current[2])
            and _neighbors(previous[3], current[3])
        ):
            return True
        previous = current
    return False


def _score(query, example, *, check=False):
    """One vote per observed step, preserving temporal order within one step."""
    a, b = query.samples, example.features
    similarity = cv.gemm(np.vstack([s[1] for s in a]), b.reshape(-1, b.shape[-1]), 1, None, 0, flags=cv.GEMM_2_T)
    # Each step stores at most three disjoint local motions.
    similarity = similarity.reshape(len(a), 3, len(b), 3)
    values = similarity.max(axis=(1, 3))
    # An onset transition may be absent from one clip. Permit a one-step
    # offset but never count the same exemplar frame as two votes.
    options = [(k, np.diagonal(values, k)) for k in (0, -1, 1)]
    result = max(
        (
            (max(0.0, min(1.0, float(path.mean()))), int(np.count_nonzero(path >= 0.84)), k)
            for k, path in options
            if len(path) >= 2
        ),
        key=lambda row: row[:2],
    )
    if check:
        return _linked(query, example, similarity, result[2])
    return result[:2]


class EventExamples:
    """Observe each frame, then teach ended IDs from subsequent visible labels.

    Use unique signal IDs per epoch. Supply active IDs or a mapping from IDs to
    cue boxes. Cue boxes are automatically excluded. Also exclude every OCR and
    control surface that could change. All coordinates are source half-open
    XYXY. Call reset() on session change. No image or label leaves the instance.
    """

    def __init__(self, *, capacity=24, max_gap_ms=350):
        if type(capacity) is not int or not 1 <= capacity <= 64 or not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("invalid capacity or frame gap")
        self.capacity = capacity
        self.max_gap = max_gap_ms
        self.reset()

    def reset(self):
        self._stream = self._previous = None
        self._legend = self._histogram = self._suspended = None
        self._active = {}
        self.assignment = None
        self._ended = OrderedDict()
        self._examples = OrderedDict()

    def _store(self, target, clip):
        target[clip.key] = clip
        if len(target) > self.capacity:
            target.popitem(last=False)

    def _transition(self, image, ms, epoch, seq, stream, reset, legend):
        identity = (epoch, image.shape, stream)
        if reset or self._stream != identity:
            held = None
            if (
                reset == "time_gap" and stream and self._legend and self._stream
                and identity[1:] == self._stream[1:] and epoch == self._stream[0] + 1
                and seq == self._seq + 1 and 0 < ms - self._ms <= 500
            ):
                # Never transfer an ID, source box, frame or unfinished clip.
                # Only locally taught examples can cross a single interruption.
                examples = [
                    replace(e, key=None, legend=None) for e in self._examples.values()
                    if e.legend == self._legend and ms - e.ms <= _MAX_EXAMPLE_AGE_MS
                ]
                if examples:
                    held = _Suspended(self._legend, self._histogram, ms + 1200, examples)
            self.reset()
            self._stream, self._suspended = identity, held
        self._legend = legend
        self._histogram = None
        if legend or self._suspended:
            # Translation-tolerant scene evidence, with no saved pixels.
            hist = cv.calcHist([image], [0, 1, 2], None, [4, 4, 4], [0, 256] * 3)
            self._histogram = hist / hist.sum()
        if held := self._suspended:
            held.examples = [e for e in held.examples if ms - e.ms <= _MAX_EXAMPLE_AGE_MS]
            if (
                not held.examples or np.abs(held.histogram - self._histogram).sum() > 0.16
                or (not held.verified and ms > held.deadline)
                or ((held.verified or legend is not None) and legend != held.legend)
            ):
                self._suspended = None
            elif legend == held.legend:
                held.verified = True

    def update(self, image, *, ms, epoch, seq, active, excluded=(), stream=None, reset=None, legend=None):
        """Return current retrievals by ID. Passing no active IDs ends all live clips.

        Optional stream and reset identify a capture boundary. The immutable
        legend must be independently verified in each frame, including exact
        positions. None denotes absent evidence, an empty tuple a conflict.
        Without this evidence no prior epoch is used.
        """
        _validate(image, ms)
        if type(seq) is not int or seq < 0:
            raise ValueError("expected nonnegative sequence")
        anchors = dict(active) if isinstance(active, dict) else dict.fromkeys(active)
        if any(type(k) not in (int, str) for k in anchors) or len(anchors) > 32:
            raise ValueError("expected at most 32 integer or string IDs")
        current = _thumbnail(image, [*excluded, *(a for a in anchors.values() if a is not None)])
        self._transition(image, ms, epoch, seq, stream, reset, legend)
        gap = self._previous is not None and (seq != self._seq + 1 or not 0 < ms - self._ms <= self.max_gap)
        if gap:
            self._suspended = None
            for clip in self._active.values():
                clip.invalid = True
        for key, prior in self._active.items():
            if key not in anchors:
                self._store(self._ended, prior)
        motions, shift = [], [0, 0]
        if anchors and self._previous is not None and not gap:
            motions, shift = _motions(self._previous, current, image.shape[1::-1])
        self._previous, self._seq, self._ms = current, seq, ms
        owned = {k: [] for k in anchors}
        unassigned = overflow = 0
        for motion in motions:
            key = _owner(motion[1], anchors)
            if key is not None and len(owned[key]) < 3:
                owned[key].append(motion)
            elif key is None:
                unassigned += 1
            else:
                overflow += 1
        # One frame only. These counts describe geometrical claims on
        # changing regions, never the identity of a semantic subject.
        self.assignment = (
            dict(components=len(motions), unassigned=unassigned, overflow=overflow,
                 kept={k: len(parts) for k, parts in owned.items()})
            if anchors else None
        )
        live = {}
        for key in anchors:
            clip = self._active.get(key) or _Clip(key, seq, ms, legend=legend)
            if clip.legend != legend:
                clip.legend = None
            clip.invalid |= key in self._examples or key in self._ended
            clip.seq, clip.ms, clip.shift = seq, ms, shift
            if owned[key] and not clip.invalid:
                features = np.zeros((3, owned[key][0][2].size), np.float32)
                for i, (_, _, descriptor) in enumerate(owned[key]):
                    features[i] = descriptor
                clip.samples.append((seq, features, [m[1] for m in owned[key]]))
            live[key] = clip
        self._active = live
        return {key: self.query(key) for key in self._active}

    def teach(self, key, label):
        """Accept a nonempty observed label once, only for an already ended clip."""
        clip = self._ended.get(key)
        if (
            not clip
            or clip.invalid
            or key in self._active
            or len(clip.samples) < 2
            or not isinstance(label, str)
            or not label.strip()
        ):
            return False
        legend = clip.legend if clip.legend == self._legend else None
        locations=tuple((seq,tuple(map(tuple,boxes))) for seq,_,boxes in clip.samples)
        example = _Example(key, label.strip(), clip.ms, np.stack([s[1] for s in clip.samples]), legend, locations)
        self._ended.pop(key)
        self._store(self._examples, example)
        if held := self._suspended:
            excess = len(held.examples) + len(self._examples) - self.capacity
            if excess > 0:
                del held.examples[:excess]
        return True

    def query(self, key):
        """Return the best supported label or unknown with a geometric similarity."""
        clip = self._active.get(key) or self._ended.get(key)
        if not clip:
            return None
        evidence = dict(
            epoch=self._stream[0],
            first_seq=clip.first_seq,
            first_ms=clip.first_ms,
            seq=clip.seq,
            ms=clip.ms,
            scroll=list(clip.shift),
            steps=len(clip.samples),
            last_motion_seq=clip.samples[-1][0] if clip.samples else None,
            boxes=[list(b) for b in clip.samples[-1][2]] if clip.samples else [],
        )
        row = dict(id=key, label=None, score=0.0, evidence=evidence)
        examples = list(self._examples.values())
        held = self._suspended
        if held and held.verified and clip.legend == held.legend:
            examples.extend(held.examples)
        if clip.invalid:
            evidence["reason"] = "discontinuous"
        elif len(clip.samples) < 2:
            evidence["reason"] = "insufficient_motion"
        elif key in self._active and clip.seq - clip.samples[-1][0] > 1:
            evidence["reason"] = "stale_motion"
        elif not examples:
            evidence["reason"] = "no_examples"
        else:
            best = {}
            for example in examples:
                score, support = _score(clip, example)
                if example.label not in best or score > best[example.label][0]:
                    best[example.label] = (score, support, example)
            ranking = sorted(best.values(), key=lambda entry: -entry[0])
            score, support, example = ranking[0]
            second = ranking[1][0] if len(ranking) > 1 else 0
            row["score"] = round(score, 4)
            evidence.update(example_id=example.key, support=support, runner_up=round(second, 4))
            if score < 0.87 or support < 2:
                evidence["reason"] = "weak"
            elif score - second < 0.055:
                evidence["reason"] = "ambiguous"
            elif not _score(clip, example, check=True):
                evidence["reason"] = "unlinked_motion"
            else:
                row["label"] = example.label
                evidence["reason"] = "matched"
        return row
