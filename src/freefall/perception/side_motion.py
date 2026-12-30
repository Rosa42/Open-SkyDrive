"""Follow visible silhouette changes on opposite sides of a line of peers.

The strips supply association evidence during a merger. They cannot supply
an action point or a new object. They expire with the current observation.
"""

import cv2 as cv
import numpy as np


class SideMotion:
    def __init__(self, axis, bands, width, starts):
        self.axis = axis
        self.bands = bands
        self.width = width
        self.starts = starts
        self.ids = self.last = None
        self.samples = 0
        self.seen_ms = None
        self.crossed = self.invalid = self.near = False

    @classmethod
    def measure(cls, members, image):
        """Sample the background just past each edge of a resting row or column."""
        if not 3 <= len(members) <= 24:
            return None
        boxes = np.asarray([m.box for m in members])
        centers = (boxes[:, :2] + boxes[:, 2:]) / 2
        axis = int(np.argmax(np.ptp(centers, axis=0)))
        normal = 1 - axis
        width, depth = np.median(boxes[:, 2:] - boxes[:, :2], axis=0)[[axis, normal]]
        if min(width, depth) < 16 or np.ptp(centers[:, normal]) > 0.12 * depth:
            return None
        plane = image if axis == 0 else image.transpose(1, 0, 2)
        h, w = plane.shape[:2]
        a = max(0, int(boxes[:, axis].min() - width * 0.25))
        b = min(w, int(boxes[:, axis + 2].max() + width * 0.25))
        lo, hi = int(boxes[:, normal].min()), int(boxes[:, normal + 2].max())
        reach = round(depth * 0.55)
        if lo < reach or hi + reach > h:
            return None
        bands = [(a, y, plane[y : y + reach, a:b].copy()) for y in (lo - reach, hi)]
        return cls(axis, bands, width, {m.id: p[axis].item() for m, p in zip(members, centers)})

    def _ends(self, image):
        ends = []
        plane = image if self.axis == 0 else image.transpose(1, 0, 2)
        for x, y, sample in self.bands:
            h, w = sample.shape[:2]
            diff = cv.absdiff(plane[y : y + h, x : x + w], sample)
            signal = (np.max(diff, axis=2) > 24).sum(axis=0)
            active = np.flatnonzero(signal >= max(2, 0.08 * h))
            if len(active) < 0.12 * self.width or np.ptp(active) > 1.6 * self.width:
                return None
            ends.append(float(x + np.average(active, weights=signal[active])))
        return ends

    def observe(self, members, image, ms, max_gap):
        if self.seen_ms is not None and ms - self.seen_ms > max_gap:
            self.invalid = True
        if self.invalid:
            return
        ends = self._ends(image)
        if not ends:
            return
        if self.ids is None:
            pair = []
            # When the first visible fragment is already past the nearest
            # neighbor, use the last independently moving pair as anchors.
            movers = [
                m.id
                for m in members
                if m.status == "moved"
                and m.id in self.starts
                and abs(sum(m.box[self.axis :: 2]) * 0.5 - self.starts[m.id]) > 0.07 * self.width
            ]
            moving = len(movers) == 2
            pool = movers if moving else list(self.starts)
            for point in ends:
                (a, uid), (b, _), *_ = sorted((abs(point - self.starts[k]), k) for k in pool)
                if a > (1.8 if moving else 0.8) * self.width or b - a < 0.15 * self.width:
                    return
                pair.append(uid)
            if pair[0] == pair[1]:
                return
            self.ids = tuple(pair)
            self.last = [self.starts[uid] for uid in pair]
            self.sign = 1 if self.last[0] < self.last[1] else -1
            self.span = abs(self.last[0] - self.last[1]) / self.width
        travel = [s * (v - u) / self.width for u, v, s in zip(self.last, ends, (self.sign, -self.sign))]
        limit = max(3.5, 0.85 * self.span) if self.samples else 3.5
        if min(travel) < -0.34 or max(travel) > limit or abs(travel[0] - travel[1]) > 0.85:
            self.invalid = True
            return
        self.samples += 1
        self.seen_ms = ms
        self.last = ends
        self.crossed |= self.sign * (ends[0] - ends[1]) > 0.65 * self.width
        if self.samples >= 2:
            self.near |= self.crossed
        if self.samples >= 2 and not self.crossed:
            self.near = any(
                abs(pos - end) < self.width
                for k, pos in self.starts.items()
                for uid, end in zip(self.ids, ends)
                if k != uid
            )

    def positions(self, members):
        if self.invalid or not self.crossed or self.samples < 2 or self.starts.keys() != {m.id for m in members}:
            return None
        return {**self.starts, **dict(zip(self.ids, self.last))}
