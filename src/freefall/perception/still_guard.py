"""Single-use, direct stationary evidence during a remote contour dispute.

This observer never returns an identity, a forecast coordinate, or a decision.
The ordinary association and strict reunion run first. All new observations
must come from the same uninterrupted outer tracker epoch and frame order.
"""

from __future__ import annotations
import cv2 as cv
from . import constellation as c


def _expand(rect, pads):
    x, y, r, b = rect
    a, d = pads
    return x - a, y - d, r + a, b + d


def _crop(im, box):
    l, t, r, b = box
    return im[t:b, l:r]


def _same(image, before, rect):
    a, b = _crop(image, rect), _crop(before, rect)
    return a.size and cv.norm(a, b, cv.NORM_INF) == 0


def _outside(image, before, zone):
    x, y, r, b = zone
    h, w = image.shape[:2]
    return all(_same(image, before, rect) for rect in ((0, 0, w, y), (0, b, w, h), (0, y, x, b), (r, y, w, b)))


def _separate(boxes):
    return all(not c._coverage(a, b) for i, a in enumerate(boxes) for b in boxes[:i])


def _swept(member, ms):
    x, y, r, b = member.box
    dx, dy = (a * (ms - member.ms) for a in member.velocity)
    return min(x, x + dx), min(y, y + dy), max(r, r + dx), max(b, b + dy)


class Still:
    """Writer-local and short lived. Store one immutable observation, never history."""

    @classmethod
    def capture(cls, members, uid, image, boxes, ms, gap, *, settling=False):
        if image.nbytes > 12 * 1024 * 1024 or any(m.misses or m.ms != ms for m in members):
            return
        moving = {m.id for m in members if m.status == "moved"}
        if settling:
            # Only a complete, realigned observation can seed a handover.
            # The next sample must independently prove this pair stopped.
            if uid in moving or len(moving) != 2 or not c._aligned_again(members):
                return
        elif moving:
            return
        if any(m.status not in ("tracked", "moved") for m in members):
            return
        sites = {m.id: m.box for m in members}
        if uid not in sites or len(sites) != len(members) or len(members) < 3:
            return
        box = sites[uid]
        size = c._size(box)
        if min(size) < 16:
            return
        rim = c._rim(image, box)
        halo = _expand(box, [round(0.20 * a) for a in size])
        if rim is None or max(cv.meanStdDev(rim)[1].ravel()) < 7:
            return
        self = cls()
        self.settling = moving
        self.sites, self.uid, self.size = sites, uid, size
        self.merge = self.pair = None
        peers = self._pool(boxes)
        if (
            len(peers) != len(sites)
            or set(peers) != set(sites.values())
            or not _separate(peers)
            or any(c._coverage(halo, b) for b in peers if b != box)
        ):
            return
        self.halo, self.box = halo, box
        self.time, self.gap = ms, gap
        self.before = image.copy()
        # Defer full-scene grouping until a measured approach. The replay
        # uses exactly the original pixels and all original detections.
        self.original = tuple(boxes)
        self.closed = False
        return self

    def _verify(self, members, image, boxes, ms, sides):
        if (
            self.closed
            or self.before.shape != image.shape
            or image.dtype != self.before.dtype
            or not 0 < ms - self.time <= self.gap
            or sides is None
            or sides.invalid
            or sides.crossed
            or sides.ids != self.pair
            or set(sides.starts) != set(self.sites)
            or {m.id for m in members} != set(self.sites)
            or self.uid in self.pair
            or any(sides.starts[k] != c._center(b)[sides.axis] for k, b in self.sites.items())
            or not _same(image, self.before, self.halo)
            or not _outside(image, self.before, self.zone)
        ):
            return False
        for m in members:
            if m.misses or (m.id in self.pair and m.status != "moved"):
                return False
            if m.id in self.pair:
                if c._coverage(_swept(m, ms), self.halo):
                    return False
            elif m.status != "tracked" or m.box != self.sites[m.id] or boxes.count(m.box) != 1 or any(m.velocity):
                return False
        return True

    def _plausible_peer(self, box):
        return any(c._scale(box, c._size(site)) <= 0.21 for site in self.sites.values())

    def _pool(self, boxes):
        still = {b for k, b in self.sites.items() if k not in self.pair} if self.pair else set()
        return [
            b
            for b in boxes
            if b not in still and (c._scale(b, self.size) <= 0.33 or self.settling and self._plausible_peer(b))
        ]

    def approach(self, members, image, boxes, ms, sides):
        # The two independent side signals must originate in a remote group.
        if (
            self.closed
            or self.pair
            or not sides
            or not sides.ids
            or len(set(sides.ids)) != 2
            or not set(sides.ids) <= self.sites.keys()
            or self.settling.intersection(sides.ids)
            or sides.samples != 1
            or sides.seen_ms != ms
        ):
            self.closed = True
            return False
        self.pair = tuple(sides.ids)
        a, b = [self.sites[k] for k in self.pair]
        bounds = tuple((min if i < 2 else max)(a[i], b[i]) for i in range(4))
        self.zone = _expand(bounds, [round(s * (0.25 if k == sides.axis else 0.4)) for k, s in enumerate(self.size)])
        x, y, r, d = self.zone
        pool = self._pool(boxes)
        self.closed = bool(
            min(x, y, image.shape[1] - r, image.shape[0] - d) <= 0
            or c._coverage(self.zone, self.halo)
            or any(c._coverage(self.zone, v) for k, v in self.sites.items() if k not in self.pair)
            or not self._verify(members, image, boxes, ms, sides)
            or len(pool) != len(self.pair)
            or not _separate(pool)
            or any(c._coverage(v, self.zone) != 1 for v in pool)
            or any(m.id in self.pair and m.box not in pool for m in members)
            or set(c._aligned_group(self.before, self.original)) != set(self.sites.values())
        )
        if not self.closed:
            self.time = ms
        return not self.closed

    def check(self, members, image, boxes, ms, sides, merged):
        if self.closed or not self.pair:
            return
        if (
            not self._verify(members, image, boxes, ms, sides)
            or not sides.near
            or sides.samples < 2
            or sides.seen_ms != merged
            or not 0 <= ms - merged <= self.gap
        ):
            self.closed = True
            return
        self.closed = True
        pool = self._pool(boxes)
        if any(c._coverage(v, self.zone) != 1 for v in pool):
            return
        if self.merge is None:
            axis = sides.axis
            if ms != merged:
                return
            broad = [
                b
                for b in boxes
                if c._scale(b, self.size) <= 1
                and c._size(b)[axis] > 1.1 * sides.width
                and b[axis] < min(sides.last) <= max(sides.last) < b[axis + 2]
                and c._coverage(b, self.zone) == 1
            ]
            if len(broad) != 1 or c._scale(broad[0], self.size) > 0.60:
                return
            body = broad[0]
            # Keep all distractors as vetoes. A fragment wholly inside the
            # disputed silhouette does not have a separate identity.
            if any(c._coverage(b, body) != 1 for b in pool):
                return
            if self.settling and any(
                b != body and (self._plausible_peer(b) or c._coverage(body, b) >= 0.5) for b in pool
            ):
                return
            self.merge = merged
            self.closed = False
            self.time = ms
            return
        if self.merge != merged or len(pool) != len(self.pair) or not _separate(pool):
            return
        # Require one directly measured peer near each original site. The
        # comparison is set occupancy, with no old peer IDs in the result.
        occupied = []
        settled = True
        for k in self.pair:
            site = self.sites[k]
            choices = [b for b in pool if c._distance(c._center(b), c._center(site), self.size) <= 0.25]
            if len(choices) != 1 or choices[0] in occupied:
                return
            b = choices[0]
            occupied.append(b)
            if c._scale(b, self.size) > 0.15 or c._appearance(c._thumb(self.before, site), c._thumb(image, b)) > 0.04:
                return
            if c._distance(c._center(b), c._center(site), self.size) > 0.10 or c._scale(b, self.size) > 0.10:
                settled = False
        if not settled:
            self.closed = False
            self.time = ms
            return
        group = c._aligned_group(image, boxes)
        complete = {b for k, b in self.sites.items() if k not in self.pair} | set(occupied)
        if len(group) != len(self.sites) or set(group) != complete or not _separate(group):
            return
        return [b for b in group if b != self.box]


class StationaryReference(c.Constellation):
    """Try to preserve a stationary member only while ordinary association is undecided."""

    def update(self, image, ms, epoch, seq, objects=None):
        self._continued = None
        packet = super().update(image, ms, epoch, seq, objects)
        if self._continued is not None and packet["target"] == self._continued:
            # Diagnostic for the original observation, never a selection or a new cue.
            packet["stationary_reobserved"] = True
        return packet

    def _clear(self):
        super()._clear()
        self._still = self._owner = None

    def _associate(self, image, boxes, ms):
        super()._associate(image, boxes, ms)
        witness, self._still = self._still, None
        owner, self._owner = self._owner, None
        if (
            not self._relation
            or self._needs_rest
            or self._candidate
            or self._isolated
            or len(self._members) != self._support
            or ms - self._relation["ms"] >= self.ttl
        ):
            return
        uid = self._relation["id"]
        if self._merged is None:
            if all(m.status == "tracked" for m in self._members):
                self._still = Still.capture(self._members, uid, image, boxes, ms, self.max_gap)
            elif (
                witness
                and owner is self._relation
                and witness.uid == uid
                and not witness.pair
                and witness.approach(self._members, image, boxes, ms, self._sides)
            ):
                self._still = witness
            elif not witness or not witness.pair:
                self._still = Still.capture(self._members, uid, image, boxes, ms, self.max_gap, settling=True)
            if self._still:
                self._owner = self._relation
            return
        if not witness or owner is not self._relation or witness.uid != uid or not witness.pair:
            return
        others = witness.check(self._members, image, boxes, ms, self._sides, self._merged)
        if not others:
            if not witness.closed:
                self._still, self._owner = witness, owner
            return
        ref = next(m for m in self._members if m.id == uid)
        ref.observe(ref.box, ms)
        ref.base = ref.box
        self._members = [ref]
        self._add(image, others, ms)
        self._sides = self._merged = self._sites = self._approach_ms = None
        self._certainty = min(self._certainty, 0.80)
        self._prior = boxes
        if witness.settling:
            self._continued = uid
