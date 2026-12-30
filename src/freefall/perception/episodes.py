"""Causal, bounded memory of repeated screen sites and their appearance transitions."""

from collections import deque
from dataclasses import dataclass

import cv2 as cv
import numpy as np

from .discovery import ious


@dataclass
class Episode:
    first: float
    last: float
    box: tuple
    sample: np.ndarray
    observations: int = 1
    continuity: int = 0


def feature(image, box, trim=0.09):
    x, y, r, b = box
    # Ignore a small rim. Frame geometry changes at different scales and during focus.
    a, c = round((r - x) * trim), round((b - y) * trim)
    return cv.resize(image[y + c : b - c, x + a : r - a], (32, 24), interpolation=cv.INTER_LINEAR)


def distance(a, b):
    return float(sum(cv.mean(cv.absdiff(a, b))[:3]) / 3)


def _contains(outer, inner):
    """Nested detections often include a fragment of a larger repeated object."""
    x, y, r, b = outer
    u, v, s, t = inner
    area = (s - u) * (t - v)
    overlap = max(0, min(r, s) - max(x, u)) * max(0, min(b, t) - max(y, v))
    return area < 0.8 * (r - x) * (b - y) and overlap >= 0.9 * area


def regions(image, state):
    h, w = image.shape[:2]
    rows = []
    for item in state["objects"]:
        if item["text"] or item["status"] == "ambiguous":
            continue
        box = item["box"]
        x, y, r, b = box
        if min(r - x, b - y) < 24 or (r - x) * (b - y) < w * h * 0.003:
            continue
        rows.append(((r - x) * (b - y), item))
    for _, item in sorted(rows, key=lambda x: -x[0])[:24]:
        patch = feature(image, item["box"])
        if max(cv.meanStdDev(patch)[1].ravel()) < 12:
            continue
        yield item, patch


class VisualHistory:
    """Remember a series of distinct states at each stable location. No frame labels."""

    def __init__(self, *, window_ms=24000, max_sites=32):
        self.window_ms = window_ms
        self.max_sites = max_sites
        self.sites = []
        self.epoch = None
        self._previous = None
        self._interval = 0.0

    @property
    def gap_ms(self):
        # The upstream epoch always wins. With intentionally sparse observations
        # allow normal sampling jitter, without joining across a missing sample.
        return min(500, max(320, 1.6 * self._interval))

    def update(self, image, state):
        ms = state["ms"]
        key = (state["stream"], state["epoch"])
        if self.epoch != key:
            self.sites.clear()
            self.epoch = key
            self._interval = 0.0
            self._previous = None
        gap_limit = self.gap_ms
        if self._previous is not None:
            dt = ms - self._previous
            if dt <= 0:
                raise ValueError("history must be chronological")
            self._interval = 0.75 * (self._interval or min(dt, 500)) + 0.25 * min(dt, 500)
        self._previous = ms
        for site in self.sites:
            while site and site[0].last < ms - self.window_ms:
                site.popleft()
        self.sites = [s for s in self.sites if s]
        boxes = np.asarray([s[-1].box for s in self.sites])
        used = set()
        for obj, patch in regions(image, state):
            box = tuple(obj["box"])
            idx = None
            if len(boxes):
                overlap = ious(box, boxes)
                j = int(overlap.argmax())
                if overlap[j] > 0.78:
                    idx = j
            if idx is None:
                if len(self.sites) < self.max_sites:
                    self.sites.append(deque([Episode(ms, ms, box, patch)], maxlen=40))
                continue
            if idx in used:
                continue
            used.add(idx)
            site = self.sites[idx]
            last = site[-1]
            gap = ms - last.last > gap_limit
            if gap or distance(patch, last.sample) > 11:
                site.append(Episode(ms, ms, box, patch, continuity=last.continuity + int(gap)))
            else:
                last.last = ms
                last.observations += 1
        if len(self.sites) == self.max_sites:
            # Retain sites which contain history. Recycle cold one-off detections.
            self.sites = [s for s in self.sites if ms - s[-1].last < 1400 or len(s) > 1]

    def retrieve(self, image, state, onset_ms, offset):
        """Resolve a time reference into one unambiguous, currently visible region."""
        if (
            self.epoch != (state["stream"], state["epoch"])
            or self._previous is None
            or state["ms"] < self._previous
            or onset_ms is None
            or type(offset) is not int
            or abs(offset) > 15
            or not 0 <= state["ms"] - onset_ms <= self.window_ms
        ):
            return None
        candidates = list(regions(image, state))
        if not candidates:
            return None
        references, active = [], []
        for site in self.sites:
            seq = [s for s in site if s.observations >= 2 and s.last - s.first >= 80]
            for j, source in enumerate(seq):
                if not source.first <= onset_ms <= source.last:
                    continue
                if site[-1].last == state["ms"]:
                    # A different detail in a still-present illustration is
                    # not a new destination for one of its disappearing parts.
                    active.append(source.box)
                    continue
                if not 0 <= j + offset < len(seq):
                    continue
                goal = seq[j + offset]
                if goal.continuity != source.continuity:
                    continue
                if any(
                    seq[i + 1].first - seq[i].last > max(350, self.gap_ms)
                    for i in range(min(j, j + offset), max(j, j + offset))
                ):
                    continue
                references.append((goal, source))
        if not references:
            return None
        matches = []
        boxes = np.asarray([o["box"] for o, _ in candidates])
        variants = {}
        for goal, source in references:
            # A subpart may have changed more or fewer times than its enclosing
            # region. Its transition count cannot override the whole sequence.
            if any(_contains(other.box, goal.box) for other, _ in references):
                continue
            x, y, r, b = goal.box
            area = (r - x) * (b - y)
            overlap = ious(goal.box, boxes)
            parents = [outer for outer in active if _contains(outer, source.box)]
            for index, (obj, patch) in enumerate(candidates):
                l, t, u, v = obj["box"]
                if overlap[index] > 0.6 or any(_contains(outer, obj["box"]) for outer in parents):
                    continue
                scale = (r - x) * (v - t) / ((b - y) * (u - l))
                if not 0.62 < scale < 1.6:
                    continue
                # A new border changes the apparent zoom even for a perfect
                # match. Compare several bounded insets at the same resolution.
                if index not in variants:
                    variants[index] = (patch, *(feature(image, obj["box"], m) for m in (0.04, 0.14)))
                diff = min(distance(goal.sample, sample) for sample in variants[index])
                if diff < 26:
                    matches.append((diff + 2000 / area, diff, obj, goal, source))
        if not matches:
            return None
        matches.sort(key=lambda x: x[0])
        best, error, obj, goal, source = matches[0]
        for score, _, second, _, _ in matches[1:]:
            if score - best > 3:
                break
            if ious(obj["box"], np.array([second["box"]]))[0] < 0.48:
                return None
        return dict(
            target=obj["id"],
            offset=offset,
            visual_error=round(error, 2),
            anchor_ms=source.first,
            sample_ms=goal.first,
            box=obj["box"],
        )
