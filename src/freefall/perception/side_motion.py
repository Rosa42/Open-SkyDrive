"""Follow visible silhouette changes on opposite sides of a line of peers.

The strips supply association evidence during a merger. They cannot supply
an action point or a new object. They expire with the current observation.
"""

import cv2 as cv
import numpy as np


def _inset(box):
    x, y, r, b = box
    dx, dy = (r - x) // 9, (b - y) // 9
    return np.s_[y + dy : b - dy, x + dx : r - dx]


def _sample(image, roi):
    return cv.resize(image[roi], (16, 16), interpolation=cv.INTER_AREA)


def _changed(a, b):
    return (cv.absdiff(a, b).max(axis=2) > 28).mean()


def _consistent(a, b):
    return sum(cv.mean(cv.absdiff(a, b))[:3]) / 765 <= 0.04


class SideMotion:
    def __init__(self, axis, bands, width, starts, interiors):
        self.axis = axis
        self.bands = bands
        self.width = width
        self.starts = starts
        self.interiors = interiors
        self._recent = None
        self._inside = None
        self.ids = self.last = None
        self.samples = 0
        self.seen_ms = None
        self.advance = self.interval = None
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
        thickness = int(np.ceil(max(2, 0.08 * reach)))
        inside = [plane[y : y + thickness, a:b].copy() for y in (lo, hi - thickness)]
        starts = {m.id: p[axis].item() for m, p in zip(members, centers)}
        interiors = {}
        for member in members:
            roi = _inset(member.box)
            interiors[member.id] = roi, _sample(image, roi)
        result = cls(axis, bands, width, starts, interiors)
        result._inside = inside
        return result

    def settling(self, members, image):
        """Keep one auxiliary observation, without moving the original anchors or strips."""
        self._recent = None
        if self.invalid or self.ids is not None or self.starts.keys() != {m.id for m in members}:
            return
        recent = {}
        for m in members:
            if m.misses or abs(sum(m.box[self.axis :: 2]) * 0.5 - self.starts[m.id]) > 0.038 * self.width:
                return
            roi, prior = self.interiors[m.id]
            inset = _inset(m.box)
            aligned = _sample(image, inset)
            if not _consistent(aligned, prior):
                return
            now = _sample(image, roi) if inset != roi else aligned
            drift = _changed(prior, now)
            if drift >= 0.60:
                return
            recent[m.id] = now, drift if inset != roi else 0.0
        self._recent = recent

    def tighter(self, members):
        """A settling line exposes more background without lateral movement."""
        if self.ids is not None or self.invalid or self.starts.keys() != {m.id for m in members}:
            return False
        if any(abs(0.5 * sum(m.box[self.axis :: 2]) - self.starts[m.id]) > 0.038 * self.width for m in members):
            return False
        _, top, sample = self.bands[0]
        lo, hi = top + sample.shape[0], self.bands[1][1]
        a, b = min(m.box[1 - self.axis] for m in members), max(m.box[3 - self.axis] for m in members)
        return lo <= a < b <= hi and b - a < hi - lo

    def _departures(self, image, ends, recent=None):
        """Two changed interiors with other changes confined to the measured overlap."""
        changed, covered = [], []
        settled = recent is not None
        for uid, (roi, prior) in self.interiors.items():
            now = _sample(image, roi)
            fraction = _changed(prior, now)
            if settled:
                previous, drift = recent[uid]
                delta = _changed(previous, now)
                # Both observations must name the same two departures. An
                # unrelated residual needs a previous measured change of
                # bounds explaining more than the new change at that site.
                if fraction >= 0.60:
                    settled = delta >= 0.60
                else:
                    settled = delta <= 0.24 and (fraction <= 0.24 or drift > delta)
            if fraction >= 0.60:
                changed.append((uid, fraction))
            elif fraction > 0.24:
                covered.append((uid, fraction))
        if len(changed) != 2:
            return []
        for k, ratio in covered:
            if not settled and (
                ratio + 0.30 > min(f for _, f in changed)
                or min(abs(self.starts[k] - end) for end in ends) > self.width * 0.65
            ):
                return []
        return [uid for uid, _ in changed]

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

    def _borders(self, image, layout):
        """Independently verify complete outlines translating across both strip boundaries."""
        if self._inside is None or self.crossed:
            return None
        if self.ids and (not self.near or self.samples < 2 or self.sign * (self.last[0] - self.last[1]) <= 0):
            return None
        plane = image if self.axis == 0 else image.transpose(1, 0, 2)
        runs = []
        for i, (x, y, sample) in enumerate(self.bands):
            h, w = sample.shape[:2]
            edge = y if i else y + h
            depth = self._inside[i].shape[0]
            top = edge - depth if i else edge
            inner = cv.absdiff(plane[top : top + depth, x : x + w], self._inside[i])
            support = (inner.max(axis=2) > 24).all(axis=0)
            if support.sum() < 0.12 * self.width:
                return None
            outer = cv.absdiff(plane[y : y + h, x : x + w], sample).max(axis=2) > 24
            # Never reinterpret a conflicting external signal. This path
            # needs a solid changed strip inside, continuing outside it.
            if outer.sum(axis=0).max() >= depth:
                return None
            active = np.flatnonzero(support & (outer[:2] if i else outer[-2:]).all(axis=0)) + x
            if not 0.12 * self.width <= len(active) <= 1.6 * self.width or np.ptp(active) != len(active) - 1:
                return None
            runs.append((edge, depth, active))
        boxes = layout()
        if not boxes or any(
            not _consistent(_sample(image, _inset(box)), self.interiors[uid][1]) for uid, box in boxes.items()
        ):
            return None
        pair, ends = [], []
        for i, (edge, depth, active) in enumerate(runs):
            hits = [
                uid for uid, b in boxes.items() if (b[3 - self.axis] - edge if i else edge - b[1 - self.axis]) >= depth
            ]
            if len(hits) != 1:
                return None
            a, b = boxes[hits[0]][self.axis :: 2]
            center = float(active.mean())
            if active[0] < a or active[-1] >= b or abs(center - (a + b) * 0.5) > self.width * 0.038:
                return None
            pair.append(hits[0])
            ends.append(center)
        if pair[0] == pair[1]:
            return None
        if self.ids and (set(pair) != set(self.ids) or self.sign * (ends[0] - ends[1]) <= 0.65 * self.width):
            return None
        return pair, ends

    def _registered(self, image, layout):
        """Two separately observed translations can explain incomplete fringe contrast.

        Require a textured interior at each departing site, a unique contour
        at every site, and opposing movement through the measured boundaries.
        A prior track can only resume just after those same two paths crossed.
        """
        if self._inside is None or self.crossed:
            return None
        if self.ids and (not self.near or self.samples < 2 or self.sign * (self.last[0] - self.last[1]) <= 0):
            return None
        boxes = layout(registered=True)
        if not boxes or boxes.keys() != self.interiors.keys():
            return None
        normal = 1 - self.axis
        pair = [None, None]
        for uid, box in boxes.items():
            roi, prior = self.interiors[uid]
            aligned = _sample(image, _inset(box))
            if not _consistent(prior, aligned):
                return None
            drift = _changed(_sample(image, roi), prior)
            # Slices are (row, column), boxes are (x, y).
            base = roi[self.axis]
            offset = (sum(box[normal::2]) - base.start - base.stop) * 0.5
            span = box[normal + 2] - box[normal]
            if drift < 0.08 and abs(offset) <= 0.02 * span:
                continue
            side = int(offset > 0)
            if (
                pair[side] is not None
                or abs(offset) < 0.035 * span
                or drift < 0.24
                or cv.meanStdDev(prior)[1].max() < 12
                or _changed(aligned, prior) > 0.25 * drift
            ):
                return None
            pair[side] = uid
        if None in pair or self.ids and set(pair) != set(self.ids):
            return None
        plane = image if self.axis == 0 else image.transpose(1, 0, 2)
        ends = []
        for i, (x, y, sample) in enumerate(self.bands):
            h, w = sample.shape[:2]
            edge = y if i else y + h
            depth = len(self._inside[i])
            box = boxes[pair[i]]
            if (box[normal + 2] - edge if i else edge - box[normal]) < max(2, 0.5 * depth):
                return None
            top = edge - depth if i else edge
            inner = cv.absdiff(plane[top : top + depth, x : x + w], self._inside[i]).max(axis=2) > 24
            outer = cv.absdiff(plane[y : y + h, x : x + w], sample).max(axis=2) > 24
            both = inner.all(axis=0) & (outer[:2] if i else outer[-2:]).all(axis=0)
            support = np.flatnonzero(both) + x
            a, b = box[self.axis :: 2]
            group = support[(support >= a) & (support < b)]
            if len(group) < 0.12 * self.width or np.ptp(group) + 1 > 1.5 * len(group):
                return None
            center = float(group.mean())
            if abs(center - (a + b) * 0.5) > 0.038 * self.width:
                return None
            # A few pixels on the retreating edge can change as well.
            # Reject a third site or a competing strong projected strip.
            c, d = boxes[pair[1 - i]][self.axis :: 2]
            signal = outer.sum(axis=0)
            rival = np.flatnonzero(signal >= 2) + x
            rival = rival[(rival < a) | (rival >= b)]
            if (
                np.any((rival < c) | (rival >= d))
                or np.any(signal[rival - x] >= depth)
                or len(support) - len(group) > 0.08 * self.width
            ):
                return None
            ends.append(center)
        if self.ids and self.sign * (ends[0] - ends[1]) <= 0.65 * self.width:
            return None
        return pair, ends

    def observe(self, members, image, ms, max_gap, *, layout=None):
        recent, self._recent = self._recent, None
        if self.seen_ms is not None and ms - self.seen_ms > max_gap:
            self.invalid = True
        if self.invalid:
            return
        ends = self._ends(image)
        direct = None
        if not ends and layout:
            proof = self._borders(image, layout) or self._registered(image, layout)
            if proof:
                direct, ends = proof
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
            # At low frame rates the first two visible fringes can be
            # closer to stationary bystanders. Use interior evidence only
            # on approach. It can never prove the crossing or its outcome.
            inferred = len(movers) != 2
            if inferred:
                movers = self._departures(image, ends, recent)
            moving = len(movers) == 2
            pool = movers if moving else list(self.starts)
            for point in ends:
                (a, uid), (b, _), *_ = sorted((abs(point - self.starts[k]), k) for k in pool)
                if a > (1.8 if moving else 0.8) * self.width or b - a < 0.15 * self.width:
                    return
                pair.append(uid)
            if pair[0] == pair[1] or direct and pair != direct:
                return
            if moving and inferred:
                span = abs(self.starts[pair[0]] - self.starts[pair[1]])
                if any(abs(end - self.starts[k]) > 0.4 * span for k, end in zip(pair, ends)):
                    return
                self.near = any(
                    abs(end - pos) < self.width for end in ends for k, pos in self.starts.items() if k not in pair
                )
            self.ids = tuple(pair)
            self.last = [self.starts[uid] for uid in pair]
            self.sign = 1 if self.last[0] < self.last[1] else -1
            self.span = abs(self.last[0] - self.last[1]) / self.width
        travel = [s * (v - u) / self.width for u, v, s in zip(self.last, ends, (self.sign, -self.sign))]
        limit = max(3.5, 0.85 * self.span) if self.samples else 3.5
        if min(travel) < -0.34 or max(travel) > limit or abs(travel[0] - travel[1]) > 0.85:
            self.invalid = True
            return
        if self.seen_ms is not None:
            self.interval = ms - self.seen_ms
            self.advance = min(travel)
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

    def positions(self, members, ms):
        if self.invalid or not self.crossed or self.samples < 2 or self.starts.keys() != {m.id for m in members}:
            return None
        positions = {**self.starts, **dict(zip(self.ids, self.last))}
        # If both fringes last coincided with independently occupied
        # positions, a final forward step can be hidden inside the row.
        # Bound the association prediction by elapsed time and speed.
        # It is never emitted: the entire group must still match uniquely.
        if self.interval and self.advance > 2 and 0 < ms - self.seen_ms <= 1.5 * self.interval:
            occupied = [x for k, x in self.starts.items() if k not in self.ids]
            if all(any(abs(end - x) < 0.25 * self.width for x in occupied) for end in self.last):
                extra = min(0.45, 0.25 * self.advance * (ms - self.seen_ms) / self.interval)
                for uid, direction in zip(self.ids, (self.sign, -self.sign)):
                    positions[uid] += direction * extra * self.width
        return positions
