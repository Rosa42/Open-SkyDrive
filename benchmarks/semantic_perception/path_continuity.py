"""Verify a change in grouping from adjacent, independently observed member boxes."""

from __future__ import annotations


def _same(a, b, translations):
    # Every corner must follow *both* supporting edges. Scale the allowed
    # localization noise to the member, never to the much wider opening.
    side = min(a[2] - a[0], a[3] - a[1], b[2] - b[0], b[3] - b[1])
    return side > 0 and all(
        abs(b[k] - a[k] - shift[k % 2]) <= side / 4 for shift in translations for k in range(4)
    )


def _union(groups, members, chosen):
    owners = {members[i][0] for i in chosen}
    if any(groups[i]["confidence"] < 0.5 for i in owners):
        return None
    boxes = [members[i][1] for i in sorted(chosen)]
    bounds = [fn(box[k] for box in boxes) for k, fn in enumerate((min, min, max, max))]
    x, y, r, b = bounds
    for index, (owner, (l, t, u, v)) in enumerate(members):
        # No partial use of a fragment and no competing evidence inside it.
        if index not in chosen and (owner in owners or (l < r and x < u and t < b and y < v)):
            return None
    return dict(
        members=boxes,
        box=bounds,
        center=[(x + r - 1) // 2, (y + b - 1) // 2],
        confidence=min(groups[i]["confidence"] for i in owners),
    )


def regroup(before, after, targets, old_gap, gap):
    """Return two observed groups only if their different partitions agree exactly."""
    translations = [
        (gap[k][0] - old_gap[k][0], gap[k][1] - old_gap[k][1]) for k in ("start", "end")
    ]
    frames = (before, after)
    items = [[(i, box) for i, g in enumerate(groups) for box in g["members"]] for groups in frames]
    seeds = [{i for i, (owner, _) in enumerate(row) if owner == target} for row, target in zip(items, targets)]
    if not all(seeds):
        return None

    def matches(side, index):
        box = items[side][index][1]
        return [
            j for j, (_, other) in enumerate(items[1 - side])
            if (_same(other, box, translations) if side else _same(box, other, translations))
        ]

    # Include only members of the unique waypoint group in at least one
    # observation. A nearby object cannot join by proximity alone.
    pairs = set()
    for side, seed in enumerate(seeds):
        for i in seed:
            hits = matches(side, i)
            if len(hits) != 1 or matches(1 - side, hits[0]) != [i]:
                return None
            pairs.add((hits[0], i) if side else (i, hits[0]))
    if not any(a in seeds[0] and b in seeds[1] for a, b in pairs):
        return None
    if len(pairs) == len(seeds[0]) == len(seeds[1]):
        return None
    merged = [_union(frames[s], items[s], {p[s] for p in pairs}) for s in (0, 1)]
    return merged if all(merged) else None


def same_route(original, rebuilt, width):
    """With fixed endpoints, linear segments differ most at a vertex of either path."""
    if original[0] != rebuilt[0] or original[-1] != rebuilt[-1]:
        return False
    tolerance = max(5, width * 0.12)
    a, b = sorted(original), sorted(rebuilt)
    for vertices, segments in ((a, b), (b, a)):
        i = 0
        for x, y in vertices:
            while segments[i + 1][0] < x:
                i += 1
            (l, t), (r, v) = segments[i : i + 2]
            if abs(y - (t + (v - t) * (x - l) / (r - l))) > tolerance:
                return False
    return True
