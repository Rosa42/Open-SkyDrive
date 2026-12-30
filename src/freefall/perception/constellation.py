"""Causal tracking of aligned, repeated regions and local reveal relations.

All templates come from the current stream. Membership, the source of a
reveal, and continuity through an overlap are hypotheses, never actions.
"""

from __future__ import annotations

from copy import copy
from dataclasses import dataclass
from math import hypot, isfinite

import cv2 as cv
import numpy as np

from .regions_fast import discover
from .side_motion import SideMotion, _consistent, _inset, _sample
from .visual_change import _validate


def _size(box):
    return box[2] - box[0], box[3] - box[1]


def _center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def _distance(a, b, size):
    return hypot((a[0] - b[0]) / size[0], (a[1] - b[1]) / size[1])


def _area(box):
    w, h = _size(box)
    return w * h


def _coverage(a, b):
    x, y, r, t = a
    u, v, d, e = b
    return max(0, min(r, d) - max(x, u)) * max(0, min(t, e) - max(y, v)) / _area(a)


def _scale(box, size):
    w, h = _size(box)
    a, b = size
    return max(w / a, a / w, h / b, b / h) - 1


def _thumb(image, box):
    x, y, r, b = box
    return cv.resize(image[y:b, x:r], (20, 20), interpolation=cv.INTER_LINEAR)


def _appearance(a, b):
    return sum(cv.mean(cv.absdiff(a, b))[:3]) / 765


def _outline(image, box):
    """Local contrast against each region's own surrounding pixels, independent of hue."""
    H, W = image.shape[:2]
    x, y, r, b = box
    u, v = round((r - x) * 0.12), round((b - y) * 0.12)
    patch = _thumb(image, (max(x - u, 0), max(y - v, 0), min(r + u, W), min(b + v, H))).astype(np.int16)
    surround = np.concatenate([patch[0], patch[-1], patch[:, 0], patch[:, -1]])
    contrast = np.max(np.abs(patch - np.median(surround, axis=0)), axis=2)
    return (contrast > max(10, contrast.max() * 0.22)).astype(np.uint8)


def _boxes(image, objects):
    h, w = image.shape[:2]
    seen = set()
    result = []
    for obj in (discover(image, limit=48) if objects is None else objects)[:96]:
        if obj.get("status") in ("ambiguous", "missing", "observed"):
            continue
        rect = tuple(obj["box"])
        x, y, r, b = rect
        if rect in seen or not (0 <= x < r <= w and 0 <= y < b <= h) or min(r - x, b - y) < 4:
            continue
        seen.add(rect)
        result.append(rect)
    return result


def _aligned_group(image, boxes):
    """Fit lines through compatible pairs. Rank using spatial extent and support."""
    area = image.shape[0] * image.shape[1]
    pool = [b for b in boxes if 0.00045 <= _area(b) / area <= 0.21 and max(_size(b)) <= 4 * min(_size(b))]
    shapes = {}
    best, group = 0, []
    for i, a in enumerate(pool):
        size = _size(a)
        neighbors = []
        for b in pool[i + 1 :]:
            if _scale(b, size) > 0.24:
                continue
            for box in (a, b):
                if box not in shapes:
                    shapes[box] = _outline(image, box)
            if cv.norm(shapes[a], shapes[b], cv.NORM_HAMMING) <= 90:
                neighbors.append(b)
        ax, ay = _center(a)
        for b in neighbors:
            bx, by = _center(b)
            dx, dy = bx - ax, by - ay
            length = hypot(dx, dy)
            if length < 0.85 * min(size):
                continue
            ux, uy = dx / length, dy / length
            along, across = abs(ux) * size[0] + abs(uy) * size[1], abs(uy) * size[0] + abs(ux) * size[1]
            loose = [(0.0, a)]
            for member in neighbors:
                x, y = _center(member)
                if abs((x - ax) * uy - (y - ay) * ux) < 0.25 * across:
                    loose.append(((x - ax) * ux + (y - ay) * uy, member))
            line = []
            for t, box in sorted(loose):
                if not line or t - line[-1][0] > 0.75 * along:
                    line.append((t, box))
            if len(line) < 2 or len(line) > 24:
                continue
            span = (line[-1][0] - line[0][0]) / along
            quality = min(1, span / (len(line) - 1)) * len(line) * _area(a) ** 0.64
            if quality > best:
                best = quality
                group = [box for _, box in line]
    return group


def _assign(cost):
    """Minimum-cost one-to-one assignment with private missing slots, rows <= columns."""
    n, m = len(cost), len(cost[0])
    u, v = [0.0] * (n + 1), [0.0] * (m + 1)
    parent, source = [0] * (m + 1), [0] * (m + 1)
    for i in range(1, n + 1):
        parent[0] = i
        j = 0
        best = [float("inf")] * (m + 1)
        used = [False] * (m + 1)
        while parent[j]:
            used[j] = True
            row = parent[j]
            delta = float("inf")
            for k in range(1, m + 1):
                if used[k]:
                    continue
                alt = cost[row - 1][k - 1] - u[row] - v[k]
                if alt < best[k]:
                    best[k], source[k] = alt, j
                if best[k] < delta:
                    delta, new = best[k], k
            for k in range(m + 1):
                if used[k]:
                    u[parent[k]] += delta
                    v[k] -= delta
                else:
                    best[k] -= delta
            j = new
        while j:
            parent[j] = parent[source[j]]
            j = source[j]
    out = [None] * n
    for k, row in enumerate(parent[1:]):
        if row:
            out[row - 1] = k
    return out, -v[0]


@dataclass
class _Member:
    id: int
    base: tuple
    box: tuple
    patch: np.ndarray
    rim: np.ndarray | None
    ms: float
    velocity: tuple = (0.0, 0.0)
    status: str = "appeared"
    misses: int = 0
    last_change: float = -float("inf")

    def predict(self, ms):
        x, y = _center(self.box)
        vx, vy = self.velocity
        return x + vx * (ms - self.ms), y + vy * (ms - self.ms)

    def cost(self, box, patch, ms):
        size = _size(self.base)
        loc = _center(box)
        delta = _distance(loc, self.predict(ms), size)
        travel = _distance(loc, _center(self.box), size)
        scale = _scale(box, size)
        if scale > 0.45 or travel > 1.5 * (self.misses + 1) or delta > 1.7:
            return 10.0
        diff = _appearance(patch, self.patch)
        return 0.54 * delta + 0.14 * travel + 0.44 * scale + 0.95 * diff

    def observe(self, box, ms):
        if not box:
            self.misses += 1
            self.status = "unresolved"
            self.last_change = ms
            return
        dt = ms - self.ms
        raw = tuple((a - b) / dt for a, b in zip(_center(box), _center(self.box)))
        self.status = "moved" if _distance(_center(box), _center(self.box), _size(self.base)) > 0.038 else "tracked"
        if self.status == "tracked":
            self.velocity = (0.0, 0.0)
        else:
            self.last_change = ms
            self.velocity = tuple(0.8 * r + 0.2 * v for r, v in zip(raw, self.velocity))
        self.box, self.ms, self.misses = box, ms, 0


def _rim(image, box):
    h, w = image.shape[:2]
    x, y, r, b = box
    u, v = round((r - x) / 5), round((b - y) / 5)
    if x < u or y < v or r + u > w or b + v > h:
        return None
    return cv.resize(image[y - v : b + v, x - u : r + u], (28, 28), interpolation=cv.INTER_LINEAR)


def _converging(members, ms):
    """A moving group is about to overlap. A single disappearance is insufficient."""
    movers = [m for m in members if m.status == "moved"]
    if len(movers) < 2 or any(m.misses for m in members):
        return False
    for m in movers:
        size = _size(m.base)
        for other in members:
            if other is m:
                continue
            before = _distance(_center(m.box), _center(other.box), size)
            after = _distance(m.predict(ms), other.predict(ms), size)
            if after < 1.10 and before - after > 0.12:
                return True
    return False


def _aligned_again(members):
    """Can remeasure the background even if tracking velocity has not settled."""
    if any(m.misses for m in members):
        return False
    available = [m.base for m in members]
    for m in members:
        compatible = [
            base
            for base in available
            if _distance(_center(m.box), _center(base), _size(base)) <= 0.10 and _scale(m.box, _size(base)) <= 0.10
        ]
        if len(compatible) != 1:
            return False
        available.remove(compatible[0])
    return True


def _separated(members, image, boxes):
    """A fast pair can brake on reappearing. Require positive evidence from every peer."""
    result = []
    for m in members:
        size = _size(m.base)
        nearby = [
            b
            for b in boxes
            if _scale(b, size) < 0.19
            and _distance(_center(b), _center(m.box), size) < 0.60
            and (
                _distance(_center(b), _center(m.box), size) < 0.43
                or sum((v - u) * s for u, v, s in zip(_center(m.box), _center(b), m.velocity)) > 0
            )
            and _appearance(_thumb(image, b), m.patch) < 0.21
        ]
        if len(nearby) != 1 or any(_coverage(nearby[0], prior) > 0.03 for prior in result):
            return None
        result.append(nearby[0])
    return result


def _resume_cost(m, box, patch, ms):
    """Score a reappearing object against pre-occlusion evidence, allowing speed changes."""
    size = _size(m.base)
    dx, dy = ((p - q) / s for p, q, s in zip(_center(box), _center(m.box), size))
    vx, vy = (v * (ms - m.ms) / s for v, s in zip(m.velocity, size))
    radius = hypot(vx, vy)
    appearance = _appearance(patch, m.patch)
    if appearance > 0.25 or _scale(box, size) > 0.20:
        return 10.0
    if radius < 0.16:
        error = hypot(dx, dy)
        if error > 0.40:
            return 10.0
    else:
        along = (dx * vx + dy * vy) / radius
        transverse = abs(dx * vy - dy * vx) / radius
        if along < 0.32 * radius or along > 2.0 * radius + 0.30 or transverse > 0.45 + 0.16 * radius:
            return 10.0
        error = transverse + 0.55 * abs(along - radius) / max(1.0, radius)
    return error + appearance + 0.65 * _scale(box, size)


def _reunite(members, image, boxes, ms, sides=None):
    """Require a complete and separated observation. Never fit a contour fragment as a track."""
    candidates = [b for b in boxes if _scale(b, _size(members[0].base)) <= 0.30]
    if len(candidates) < len(members):
        return None
    patches = [_thumb(image, b) for b in candidates]
    positions = sides.positions(members, ms) if sides else None
    if positions:

        def cost(m, b, p):
            axis = sides.axis
            center = _center(b)
            delta = (center[axis] - positions[m.id]) / sides.width
            lateral = abs(delta)
            # A visible edge may vanish as the member comes back onto
            # the line. Allow travel in the measured direction only.
            if m.id in sides.ids:
                sign = sides.sign if m.id == sides.ids[0] else -sides.sign
                if sign * delta > 0:
                    lateral *= 0.45
            across = abs(center[1 - axis] - _center(m.base)[1 - axis]) / _size(m.base)[1 - axis]
            diff = _appearance(p, m.patch)
            if lateral > 0.58 or across > 0.38 or diff > 0.25 or _scale(b, _size(m.base)) > 0.21:
                return 10.0
            return lateral + 0.4 * across + diff

        costs = [[cost(m, b, p) for b, p in zip(candidates, patches)] for m in members]
    else:
        costs = [[_resume_cost(m, b, p, ms) for b, p in zip(candidates, patches)] for m in members]
    order, best = _assign(costs)
    resolved = []
    for row, col in zip(costs, order):
        box, score = candidates[col], row[col]
        if score > 0.90 or any(_coverage(box, prior) > 0.08 for prior in resolved):
            return None
        if any(other != col and val < score + 0.25 for other, val in enumerate(row)):
            row[col] = 10.0
            _, alternative = _assign(costs)
            row[col] = score
            if alternative - best <= 0.25:
                return None
        resolved.append(box)
    return resolved


def _edge_layout(members, image, boxes, sides, ms, max_gap, merged, *, registered=False):
    """Require every original site to be occupied by a unique, direct, aligned contour."""
    if (
        sides.starts.keys() != {m.id for m in members}
        or any(m.misses or ms - m.ms > max_gap for m in members)
        or (sides.ids is None) != (merged is None)
        or (merged is not None and sides.seen_ms != merged)
    ):
        return None
    pool = [b for b in boxes if _scale(b, _size(members[0].base)) <= 0.33]
    if len(pool) != len(members) or any(_coverage(a, b) > 0.03 for i, a in enumerate(pool) for b in pool[:i]):
        return None
    axis = sides.axis
    _, y, strip = sides.bands[0]
    normal = (y + strip.shape[0] + sides.bands[1][1]) * 0.5
    # Two measured integer centers can each be rounded by half a pixel.
    # Only the independently texture-registered path can use that allowance.
    rounding = int(registered)
    result = {}
    for m in members:
        size = _size(m.base)
        point = [normal, normal]
        point[axis] = sides.starts[m.id]
        hits = [
            b for b in pool
            if _distance(_center(b), point, size) <= 0.10 + rounding / max(size) and _scale(b, size) <= 0.10
        ]
        if len(hits) != 1:
            return None
        box = hits[0]
        if (
            abs(_center(box)[axis] - point[axis]) > 0.038 * sides.width + rounding
            or _appearance(_thumb(image, box), m.patch) > 0.21
        ):
            return None
        result[m.id] = box
        pool.remove(box)
    return result


def _visible_merge(members, image, boxes, sides, sites, ms, direct):
    """One compact outline must account for both strips, with every other peer still visible."""
    if (
        not sites
        or not sides
        or sides.invalid
        or sides.crossed
        or not sides.near
        or sides.samples != 2
        or not sides.ids
        or sides.seen_ms != ms
        or ms - direct != sides.interval
        or sides.sign * (sides.last[0] - sides.last[1]) <= 0
        or sites.keys() != {m.id for m in members}
        or any(m.misses or m.ms != direct for m in members)
    ):
        return False
    axis = sides.axis
    size = _size(members[0].base)
    combined = [
        b
        for b in boxes
        if _scale(b, size) <= 0.60
        and _size(b)[axis] > 1.1 * sides.width
        and b[axis] < min(sides.last) <= max(sides.last) < b[axis + 2]
    ]
    if len(combined) != 1:
        return False
    outline = combined[0]
    moving = [m.box for m in members if m.id in sides.ids]
    lo = min(b[axis] for b in [outline, *moving])
    hi = max(b[axis + 2] for b in [outline, *moving])
    stationary = {m.box for m in members if m.id not in sides.ids}
    for m in members:
        if m.id in sides.ids:
            if not outline[1 - axis] < _center(m.box)[1 - axis] < outline[3 - axis]:
                return False
            continue
        if (
            m.box not in boxes
            or (m.box[axis] < hi and lo < m.box[axis + 2])
            or _appearance(_thumb(image, m.box), sites[m.id][1]) > 0.04
        ):
            return False
    # A nested detail cannot be a full, independently assignable peer.
    return all(
        b in stationary
        or b == outline
        or (
            _coverage(b, outline) == 1
            and _coverage(outline, b) < 0.5
            and all(_scale(b, _size(m.base)) > 0.21 for m in members)
        )
        for b in boxes
        if _scale(b, size) <= 0.33
    )


def _inverted_reunion(members, image, boxes, sides, sites, ms, max_gap, direct, merged):
    """Verify an incipient crossing against separate contours before and after the merge."""
    if (
        not sites
        or sides.invalid
        or sides.crossed
        or not sides.near
        or sides.samples != 2
        or not sides.ids
        or direct is None
        or merged is None
        or merged != sides.seen_ms
        or merged - direct != sides.interval
        or not 0 < ms - direct <= max_gap
        or sides.sign * (sides.last[0] - sides.last[1]) <= 0
        or not sides._inside
        or sites.keys() != sides.starts.keys()
        or sites.keys() != {m.id for m in members}
        or any(m.misses or m.ms != direct for m in members)
    ):
        return None
    axis = sides.axis
    normal = 1 - axis
    pool = [b for b in boxes if _scale(b, _size(members[0].base)) <= 0.33]
    if len(pool) != len(members) or any(_coverage(a, b) for i, a in enumerate(pool) for b in pool[:i]):
        return None
    for m in members:
        if m.id not in sides.ids:
            if m.status != "tracked" or m.box != sites[m.id][0]:
                return None
            continue
        i = sides.ids.index(m.id)
        sign = sides.sign if not i else -sides.sign
        if m.status != "moved" or sign * m.velocity[axis] <= 0 or sign * (sides.last[i] - _center(m.box)[axis]) <= 0:
            return None
    checked = _recheck_fringe(members, image, boxes, sides, sites, ms, max_gap, narrow=True)
    if not checked:
        return None
    restored, signals = checked
    current = {m.id: box for m, box in zip(members, restored)}
    for m, box in zip(members, restored):
        center, size = _center(box), _size(m.box)
        if (
            _scale(box, size) > 0.10
            or _appearance(_thumb(image, box), sites[m.id][1]) > 0.04
            or not _consistent(_sample(image, _inset(box)), sides.interiors[m.id][1])
        ):
            return None
        if m.id not in sides.ids:
            if _distance(center, _center(m.box), size) > 0.038:
                return None
            continue
        i = sides.ids.index(m.id)
        direction = 1 if i else -1
        if (
            direction * (center[normal] - _center(sites[m.id][0])[normal]) < 0.035 * size[normal]
            or abs(center[normal] - _center(m.box)[normal]) > 0.038 * size[normal]
        ):
            return None
        # Check the full original strip, including everywhere outside the local probe.
        x = sides.bands[i][0]
        signal = signals[i]
        a, b = box[axis::2]
        c, d = current[sides.ids[1 - i]][axis::2]
        rival = x + np.flatnonzero(signal >= 2)
        rival = rival[(rival < a) | (rival >= b)]
        if np.any((rival < c) | (rival >= d)) or np.any(signal[rival - x] >= len(sides._inside[i])):
            return None
    return restored


def _local_reunion(members, image, boxes, sides, sites, ms, max_gap):
    """Recheck one shallow fringe against measured background outside a shorter outline.

    Only an already observed crossing can use this. A probe that fails the
    ordinary strip test or assignment cannot advance the live motion state.
    """
    if (
        not sites
        or not sides.crossed
        or sides.samples < 2
        or sides.seen_ms == ms
        or sites.keys() != sides.starts.keys()
        or sites.keys() != {m.id for m in members}
    ):
        return None
    if any(m.misses or m.box != sites[m.id][0] for m in members):
        return None
    pool = [b for b in boxes if _scale(b, _size(members[0].base)) <= 0.33]
    if len(pool) != len(members) or any(_coverage(a, b) > 0.03 for i, a in enumerate(pool) for b in pool[:i]):
        return None
    axis = sides.axis
    for box, patch in sites.values():
        size = _size(box)
        hits = [b for b in pool if _distance(_center(b), _center(box), size) <= 0.10 and _scale(b, size) <= 0.10]
        if len(hits) != 1 or _appearance(_thumb(image, hits[0]), patch) > 0.04:
            return None
        if abs(_center(hits[0])[axis] - _center(box)[axis]) > 0.038 * sides.width:
            return None
        pool.remove(hits[0])

    checked = _recheck_fringe(members, image, boxes, sides, sites, ms, max_gap, narrow=False)
    return checked[0] if checked else None


def _recheck_fringe(members, image, boxes, sides, sites, ms, max_gap, *, narrow):
    """Use measured exterior only. Re-run the ordinary depth, width and crossing tests."""
    axis = sides.axis
    plane = image if axis == 0 else image.transpose(1, 0, 2)
    probe = copy(sides)
    probe.bands = list(sides.bands)
    signals = []
    extended = False
    for i, (x, y, sample) in enumerate(sides.bands):
        h, w = sample.shape[:2]
        signal = (cv.absdiff(plane[y : y + h, x : x + w], sample).max(axis=2) > 24).sum(axis=0)
        signals.append(signal)
        strong = np.count_nonzero(signal >= max(2, 0.08 * h))
        if narrow and not strong:
            return None
        if strong >= (0.12 * sides.width if narrow else 1):
            continue
        # The original exterior must already identify one continuous run.
        # Do not crop out any competing activity or repair two missing ends.
        run = x + np.flatnonzero(signal >= 2)
        if extended or len(run) < 0.12 * sides.width or np.ptp(run) != len(run) - 1:
            return None
        anchors = [sites[k][0] for k in sides.ids if sites[k][0][axis] <= run[0] and run[-1] < sites[k][0][axis + 2]]
        if len(anchors) != 1:
            return None
        box = anchors[0]
        extra = y - box[3 - axis] if i else box[1 - axis] - y - h
        if not 0 < extra <= len(sides._inside[i]):
            return None
        a, b = box[axis::2]
        part = slice(a - x, b - x)
        outside = sample[:, part]
        strip = sides._inside[i][-extra:, part] if i else sides._inside[i][:extra, part]
        if np.abs(strip.astype(np.int16) - (outside[:1] if i else outside[-1:])).max() > 24:
            return None
        # Increase the sampled height along with the evidence requirement.
        joined = np.vstack((strip, outside) if i else (outside, strip))
        probe.bands[i] = (a, y - extra if i else y, joined)
        extended = True
    if not extended:
        return None
    probe.observe(members, image, ms, max_gap)
    if probe.invalid or probe.seen_ms != ms or not probe.crossed or probe.samples != sides.samples + 1:
        return None
    restored = _reunite(members, image, boxes, ms, probe)
    if not restored:
        return None
    for m, box in zip(members, restored):
        if m.id in probe.ids and abs(probe.last[probe.ids.index(m.id)] - _center(box)[axis]) > 0.038 * probe.width:
            return None
    return restored, signals


def _isolated_layout(members, uid, image, boxes, sides, ms, max_gap, merged):
    """Witness a stationary reference during one remote merger, then a complete new layout.

    Never assign a disputed identity. Both frames must account for every
    peer, including the visible merged outline in the first observation.
    """
    if (
        not sides
        or sides.invalid
        or not sides.near
        or sides.crossed
        or sides.samples < 2
        or sides.seen_ms != (ms if merged is None else merged)
        or uid in sides.ids
        or sides.starts.keys() != {m.id for m in members}
        or any(m.misses or ms - m.ms > max_gap for m in members)
    ):
        return None
    movers = [m for m in members if m.id in sides.ids]
    still = [m for m in members if m.id not in sides.ids]
    if any(m.status != "moved" for m in movers) or any(m.status != "tracked" for m in still):
        return None
    ref = next(m for m in still if m.id == uid)
    axis, size = sides.axis, _size(ref.box)
    normal = _center(ref.box)[1 - axis]
    swept = list(sides.last)
    for m in movers:
        swept.extend([sides.starts[m.id], _center(m.box)[axis], m.predict(ms)[axis]])
    margin = 1.2 * sides.width
    if any(min(swept) - margin <= _center(m.box)[axis] <= max(swept) + margin for m in still):
        return None
    pool = [b for b in boxes if _scale(b, size) <= 0.33]
    if merged is None:
        combined = [
            b
            for b in boxes
            if _scale(b, size) <= 0.60
            and _size(b)[axis] > 1.1 * sides.width
            and b[axis] < min(sides.last) <= max(sides.last) < b[axis + 2]
            and b[1 - axis] < normal < b[3 - axis]
        ]
        if len(combined) != 1 or any(_coverage(m.box, combined[0]) for m in still):
            return None
        pool = [b for b in pool if b != combined[0]]
    expected = still if merged is None else members
    if len(pool) != len(expected) or any(_coverage(a, b) > 0.03 for i, a in enumerate(pool) for b in pool[:i]):
        return None
    observed = {}
    for m in expected:
        point = list(_center(m.box))
        stationary = m.id not in sides.ids
        if not stationary:
            # Check occupancy of the original line, not who now occupies it.
            point[axis], point[1 - axis] = sides.starts[m.id], normal
        radius = 0.038 if stationary else 0.10
        hits = [b for b in pool if _distance(_center(b), point, size) <= radius and _scale(b, size) <= 0.10]
        if len(hits) != 1:
            return None
        box = hits[0]
        pool.remove(box)
        if _appearance(_thumb(image, box), m.patch) > (0.04 if stationary else 0.21):
            return None
        if stationary:
            rim = _rim(image, box)
            if m.rim is None or rim is None or max(cv.meanStdDev(rim)[1].ravel()) < 7 or _appearance(rim, m.rim) > 0.04:
                return None
        observed[m.id] = box
    return observed


def _local(image, member, ms):
    """A local screen template can recover still-visible parts of a merged contour."""
    h, w = image.shape[:2]
    u, v = _size(member.base)
    x, y = member.predict(ms)
    l, t = max(0, round(x - u * 1.15)), max(0, round(y - v * 1.15))
    r, b = min(w, round(x + u * 1.15)), min(h, round(y + v * 1.15))
    if r - l < 1.4 * u or b - t < 1.4 * v or member.rim is None:
        return None
    small = cv.resize(
        image[t:b, l:r], (round((r - l) * 20 / u), round((b - t) * 20 / v)), interpolation=cv.INTER_LINEAR
    )
    # Two corners can suffice when the opposite side is covered. All four
    # maps vote in the same translation coordinates, including a small halo.
    H, W = small.shape[:2]
    votes = np.zeros((H - 27, W - 27), np.float32)
    for a, c in ((0, 0), (0, 16), (16, 0), (16, 16)):
        patch = member.rim[c : c + 12, a : a + 12]
        if max(cv.meanStdDev(patch)[1].ravel()) < 7:
            continue
        region = small[c : H - 16 + c, a : W - 16 + a]
        corr = cv.matchTemplate(region, patch, cv.TM_CCOEFF_NORMED)
        votes += np.maximum(corr - 0.63, 0)
    _, score, _, (i, j) = cv.minMaxLoc(votes)
    if score < 0.4:
        return None
    votes[max(0, j - 2) : j + 3, max(0, i - 2) : i + 3] = 0
    if cv.minMaxLoc(votes)[1] > 0.9 * score:
        return None
    l += round((i + 4) * u / 20)
    t += round((j + 4) * v / 20)
    return (l, t, l + u, t + v) if l + u <= w and t + v <= h else None


class Constellation:
    """One writer per surface. Unresolved members never emit extrapolated coordinates.

    Confidence is an evidence score, not a probability. It uses overlap of
    repeated observations, caps on occlusion gaps and assignment separation.
    """

    def __init__(self, *, max_gap_ms=250, ttl_ms=20000):
        if not all(isfinite(t) and t > 0 for t in (max_gap_ms, ttl_ms)):
            raise ValueError("positive finite times required")
        self.max_gap = max_gap_ms
        self.ttl = ttl_ms
        self._serial = 0
        self._needs_rest = False
        self._epoch = self._seq = self._ms = self._shape = None
        self._clear()

    def _clear(self):
        self._members = []
        self._relation = self._candidate = self._stable = None
        self._prior = []
        self._certainty = 0.0
        self._support = 0
        self._scan = -float("inf")
        self._merged = None
        self._isolated = False
        self._sides = None
        self._sites = None
        self._approach_ms = None
        self._just_separated = False

    def _measure(self, image, boxes):
        self._sites = None
        sides = SideMotion.measure(self._members, image)
        if sides and len(self._members) == self._support:
            peers = {b for b in boxes if _scale(b, _size(self._members[0].base)) <= 0.33}
            if peers == {m.box for m in self._members} and not any(
                _coverage(a, b) for a in peers for b in peers if a != b
            ):
                self._sites = {m.id: (m.box, _thumb(image, m.box)) for m in self._members}
        return sides

    def end_selection(self):
        """Retire all evidence from the previous interaction, keeping IDs monotonic."""
        self._clear()
        self._needs_rest = True

    def _add(self, image, boxes, ms):
        for box in boxes:
            self._serial += 1
            self._members.append(_Member(self._serial, box, box, _thumb(image, box), _rim(image, box), ms))
        self._support = max(self._support, len(self._members))
        self._stable = None
        self._scan = ms

    def _expand(self, image, boxes, ms):
        """A partial line can be visible at initialization or after an occlusion."""
        self._scan = ms
        group = _aligned_group(image, boxes)
        if len(group) <= len(self._members) or len(group) < self._support:
            return
        # Only a superset with unambiguous support for each survivor can
        # extend a line. Never transfer an identity to another layout.
        for member in self._members:
            matches = [b for b in group if min(_coverage(b, member.box), _coverage(member.box, b)) > 0.68]
            if len(matches) != 1:
                return
            group.remove(matches[0])
        self._add(image, group, ms)
        self._prior = boxes

    def _retire(self, expired, ms):
        """Keep an uninterrupted stationary target outside the lost members' swept bounds."""
        target = self._relation and next(m for m in self._members if m.id == self._relation["id"])
        if not target or target.misses or target.last_change > min(m.ms for m in expired):
            self._clear()
            return
        x, y = _center(target.box)
        for m in expired:
            a, b = _center(m.box)
            c, d = m.predict(ms)
            w, h = (max(u, v) for u, v in zip(_size(target.box), _size(m.box)))
            if min(a, c) - w <= x <= max(a, c) + w and min(b, d) - h <= y <= max(b, d) + h:
                self._clear()
                return
        lost = {m.id for m in expired}
        self._members = [m for m in self._members if m.id not in lost]
        self._stable = None

    def _associate(self, image, boxes, ms):
        members = self._members
        prior_overlap, self._just_separated = self._just_separated, False
        if self._sides:
            self._sides.observe(
                members,
                image,
                ms,
                self.max_gap,
                layout=lambda registered=False: _edge_layout(
                    members, image, boxes, self._sides, ms, self.max_gap, self._merged, registered=registered
                ),
            )
            if self._merged is not None and self._sides.invalid and self._sides.near:
                self._clear()
                return
        near = self._sides and self._sides.near and not self._sides.invalid
        occluding = self._relation and (self._merged is not None or near or _converging(members, ms))
        if (prior_overlap or occluding) and self._merged is None and not near:
            separate = _separated(members, image, boxes)
            if separate:
                for member, box in zip(members, separate):
                    member.observe(box, ms)
                return
        if occluding:
            # Fitting a merged silhouette to a single member can reverse its
            # velocity and steal the identity of a stationary neighbor. Retain
            # the whole last clean observation during a short, *observed*
            # collision. A stream discontinuity still clears it immediately.
            limit = min(900, 3.6 * self.max_gap) if near else min(450, 1.8 * self.max_gap)
            if not boxes or self._merged is not None and ms - self._merged > limit:
                self._clear()
                return
            restored = _reunite(members, image, boxes, ms, self._sides)
            if self._sides and self._sides.seen_ms != ms:
                if not restored and near and self._merged is not None and ms - self._merged <= self.max_gap:
                    if self._sides.crossed:
                        restored = _local_reunion(members, image, boxes, self._sides, self._sites, ms, self.max_gap)
                    else:
                        restored = _inverted_reunion(
                            members,
                            image,
                            boxes,
                            self._sides,
                            self._sites,
                            ms,
                            self.max_gap,
                            self._approach_ms,
                            self._merged,
                        )
                # No second chance after any interruption in paired observations.
                self._sites = None
            if restored:
                self._isolated = False
                if self._merged is not None:
                    self._just_separated = True
                    self._certainty = min(self._certainty, 0.80)
                self._merged = None
                self._sides = None
                for member, box in zip(members, restored):
                    member.observe(box, ms)
                return
            if self._merged is None or self._isolated:
                uid = self._relation["id"]
                layout = _isolated_layout(members, uid, image, boxes, self._sides, ms, self.max_gap, self._merged)
                self._isolated = self._merged is None and layout is not None
                if self._merged is not None and layout:
                    ref = next(m for m in members if m.id == uid)
                    ref.observe(layout.pop(uid), ms)
                    ref.base = ref.box
                    self._members = [ref]
                    self._add(image, list(layout.values()), ms)
                    self._sides = self._merged = None
                    self._certainty = min(self._certainty, 0.80)
                    return
            if self._merged is None:
                if self._approach_ms is not None and not _visible_merge(
                    members, image, boxes, self._sides, self._sites, ms, self._approach_ms
                ):
                    self._approach_ms = None
                self._merged = ms
            return
        plausible = [box for box in boxes if _scale(box, _size(members[0].base)) <= 0.6]
        for member in members:
            if any(
                _scale(b, _size(member.base)) < 0.33
                and _distance(member.predict(ms), _center(b), _size(member.base)) < 0.43
                for b in plausible
            ):
                continue
            recovered = _local(image, member, ms)
            if recovered and not any(
                _coverage(recovered, b) > 0.58 and _scale(b, _size(member.base)) < 0.33 for b in plausible
            ):
                plausible.append(recovered)
        patches = [_thumb(image, b) for b in plausible]
        costs = []
        for i, m in enumerate(members):
            line = [m.cost(b, p, ms) for b, p in zip(plausible, patches)]
            costs.append(line + [0.94 if k == i else 10.0 for k in range(len(members))])
        assignment, best = _assign(costs)
        minima = [min(row) for row in costs]
        independent = sum(minima)
        for i, m in enumerate(members):
            j = assignment[i]
            matched = j < len(plausible)
            if matched:
                # A near-equal global assignment can exchange several IDs.
                saved = costs[i][j]
                costs[i][j] = 10.0
                # Sum of independent row minima is a cheap lower bound. Only
                # rerun assignment on rows with a competitive alternative.
                alternate = independent - minima[i] + min(costs[i])
                if alternate - best < 0.32:
                    _, alternate = _assign(costs)
                costs[i][j] = saved
                matched = alternate - best > 0.09
                if matched and self._relation and m.id == self._relation["id"]:
                    self._certainty = min(self._certainty, 1 / (1 + 0.2 * m.misses), 0.5 + 1.5 * (alternate - best))
            m.observe(plausible[j] if matched else None, ms)

        if self._sides and self._sides.samples == 1 and self._sides.seen_ms == ms and self._sites:
            # The last separate contours must be direct observations, never local predictions.
            peers = {b for b in boxes if _scale(b, _size(members[0].base)) <= 0.33}
            if (
                len(peers) == len(members)
                and not any(m.misses for m in members)
                and peers == {m.box for m in members}
                and not any(_coverage(a, b) for a in peers for b in peers if a != b)
            ):
                self._approach_ms = ms

    def _reveal(self, boxes, ms, seq):
        # A committed reference can only expire or be retired. Fragments
        # from subsequent overlaps cannot nominate a different identity.
        if self._relation or self._needs_rest or any(m.misses for m in self._members):
            self._candidate = None
            return
        displaced = []
        for m in self._members:
            shift = _distance(_center(m.box), _center(m.base), _size(m.base))
            if shift >= 0.26:
                displaced.append((m, shift))
        if len(displaced) != 1 or displaced[0][1] > 1.85:
            self._candidate = None
            return
        member, _ = displaced[0]
        if any(m is not member and m.status == "moved" for m in self._members):
            self._candidate = None
            return
        candidates = []
        for b in boxes:
            if not 0.018 <= _area(b) / _area(member.base) <= 0.42 or _coverage(b, member.base) < 0.68:
                continue
            if any(_coverage(b, other.box) > 0.18 for other in self._members):
                continue
            if any(_coverage(b, old) > 0.6 and _coverage(old, b) > 0.5 for old in self._prior):
                continue
            candidates.append(b)
        if not candidates or any(_coverage(box, candidates[0]) < 0.25 for box in candidates[1:]):
            self._candidate = None
            return
        rect = max(candidates, key=_area)
        if self._candidate and self._candidate[0] == member.id and _coverage(rect, self._candidate[1]) > 0.62:
            self._relation = dict(id=member.id, box=list(rect), seq=seq, ms=ms, kind="revealed")
            self._certainty = min(_coverage(rect, self._candidate[1]), _coverage(self._candidate[1], rect))
        self._candidate = member.id, rect

    def update(self, image, ms, epoch, seq, objects=None):
        _validate(image, ms)
        if type(epoch) is not int or type(seq) is not int or min(epoch, seq) < 0:
            raise ValueError("invalid epoch or sequence")
        reset = (
            epoch != self._epoch
            or image.shape != self._shape
            or seq != self._seq + 1
            or not 0 < ms - self._ms <= self.max_gap
        )
        if reset:
            self._clear()
            self._needs_rest = False
        self._epoch, self._seq, self._ms, self._shape = epoch, seq, ms, image.shape
        boxes = _boxes(image, objects)
        reason = "no_group"
        had_relation = self._relation is not None
        if self._members:
            self._associate(image, boxes, ms)
            if self._merged is not None:
                if ms - self._relation["ms"] >= self.ttl:
                    self._clear()
                else:
                    self._stable = None
                    return dict(
                        tracks=[dict(id=m.id, box=None, status="unresolved", velocity=None) for m in self._members],
                        target=None,
                        box=None,
                        confidence=0.0,
                        reason="overlap",
                        moving=True,
                        relation=dict(self._relation),
                        stable_ms=0,
                    )
            expired = [m for m in self._members if m.misses > 4 or ms - m.ms > self.max_gap]
            if expired:
                self._retire(expired, ms)
                reason = "identity_lost"
        if self._relation and ms - self._relation["ms"] >= self.ttl:
            self._relation = self._candidate = None
            self._sides = None
            self._prior = boxes
        if len(self._members) < self._support and (
            not self._relation or any(m.id == self._relation["id"] and m.status != "tracked" for m in self._members)
        ):
            self._clear()
        if had_relation and self._relation is None:
            # Broken contours at the trailing edge of a collision are
            # not a fresh reveal. Require a new stable reference image.
            self._needs_rest = True
        if not self._members:
            self._add(image, _aligned_group(image, boxes), ms)
            self._prior = boxes
        self._reveal(boxes, ms, seq)
        moving = any(m.status in ("moved", "unresolved") for m in self._members)
        if (
            self._members
            and not moving
            and not self._candidate
            and (len(self._members) < self._support or (not self._relation and ms - self._scan >= 180))
        ):
            self._expand(image, boxes, ms)
        incomplete = len(self._members) < self._support
        moving = moving or incomplete
        if moving or not self._members:
            self._stable = None
        elif self._stable is None:
            self._stable = ms
        stable_ms = ms - self._stable if self._stable is not None else 0
        if (
            self._relation
            and not self._candidate
            and (
                not moving
                or not incomplete
                and (self._sides is None or self._sides.seen_ms != ms)
                and _aligned_again(self._members)
            )
        ):
            if self._sides is None or self._sides.ids is not None:
                self._sides = self._measure(image, boxes)
            elif not incomplete and (moving or self._sides.tighter(self._members)) and _aligned_again(self._members):
                # Refine only a directly observed, uncontested group. Local
                # template matches cannot certify a new background sample.
                peers = {b for b in boxes if _scale(b, _size(self._members[0].base)) <= 0.33}
                if peers == {m.box for m in self._members}:
                    if self._sides.tighter(self._members):
                        self._sides = self._measure(image, boxes) or self._sides
                    else:
                        self._sides.settling(self._members, image)
        if stable_ms >= 180 and not self._candidate:
            self._needs_rest = False
            for m in self._members:
                m.base = m.box
            self._prior = boxes
        tracks = [
            dict(
                id=m.id,
                box=None if m.misses else list(m.box),
                status=m.status,
                velocity=[round(d * 1000, 2) for d in m.velocity],
            )
            for m in self._members
        ]
        selected = None
        if self._members:
            reason = "unmarked"
        if self._relation:
            if incomplete or any(m.misses for m in self._members):
                reason = "unresolved"
            else:
                selected = next(t for t in tracks if t["id"] == self._relation["id"])
                reason = "observed"
        return dict(
            tracks=tracks,
            target=selected["id"] if selected else None,
            box=selected["box"] if selected else None,
            confidence=self._certainty if selected else 0.0,
            reason="discontinuity" if reset else reason,
            relation=dict(self._relation) if self._relation else None,
            moving=moving,
            stable_ms=stable_ms,
        )
