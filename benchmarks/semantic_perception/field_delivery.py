"""One fresh OCR publication for an already observed post-write table.

The old fragment can only veto a delivery. Every positive observation must
be read independently in a single raw and accepted batch in the current epoch.
"""

from bisect import bisect_right
from math import isfinite


def _receipt(state):
    return tuple(state[k] for k in ("stream", "epoch", "seq", "ms", "width", "height"))


def _intersects(rect, box):
    x, y, r, b = rect
    l, t, u, v = box
    return x < u and r > l and y < v and b > t


def fragment(state, grid):
    """Remember only the exact last projected fragment as a negative guard."""
    cells = tuple(
        (
            c["row"],
            c["col"],
            tuple(c["box"]),
            c["text"],
            tuple(c["text_ids"]),
            c["header"],
            c["ink"],
            c.get("entry", False),
            c["ambiguous"],
        )
        for c in grid["cells"]
    )
    objects = []
    for obj in state["objects"]:
        if not obj.get("text") or not _intersects(obj["box"], grid["box"]):
            continue
        stamp = (obj.get("evidence") or {}).get("text") or {}
        objects.append(
            (
                obj["id"],
                obj["status"],
                obj["text"],
                tuple(obj["box"]),
                obj.get("since"),
                stamp.get("seq"),
                stamp.get("ms"),
            )
        )
    return cells, tuple(objects)


def _rows(data, layout):
    """Require one unambiguous measurement for every line touching the table."""
    box, xs, ys, _, _ = layout
    result = {}
    for item in data:
        rect = item.get("box")
        if not rect or len(rect) != 4 or not all(type(k) in (int, float) and isfinite(k) for k in rect):
            return None
        l, t, r, b = rect
        if not (l < r and t < b):
            return None
        if not _intersects(rect, box):
            continue
        i, j = bisect_right(ys, (t + b) / 2) - 1, bisect_right(xs, (l + r) / 2) - 1
        if not (0 <= i < len(ys) - 1 and 0 <= j < len(xs) - 1) or (i, j) in result or not item.get("text"):
            return None
        area = (min(r, xs[j + 1]) - max(l, xs[j])) * (min(b, ys[i + 1]) - max(t, ys[i]))
        if area < 0.78 * (r - l) * (b - t):
            return None
        result[i, j] = item["text"]
    return result


def stage(table, state, sample, accepted, rows):
    if not table.reference or not table.gap or not accepted or not rows:
        return None
    first, layout, cells = table.reference
    if (
        (sample.stream, sample.epoch) != (state["stream"], state["epoch"])
        or table.times.get(sample.seq) != sample.ms
        or not first[0] <= table.gap[0] < sample.seq < state["seq"]
        or not first[1] < sample.ms <= state["ms"] <= sample.ms + 1200
    ):
        return None
    stamp = dict(seq=sample.seq, ms=sample.ms)
    if any((o.get("evidence") or {}).get("text") != stamp for o in accepted):
        return None
    reference = {k: v[0] for k, v in cells.items() if v[0]}
    if _rows(rows, layout) != reference or _rows(accepted, layout) != reference:
        return None
    return _receipt(state), (sample.seq, sample.ms), list(accepted)


def read(staged, table, state, grid, original):
    receipt, stamp, current = staged
    if (
        receipt != _receipt(state)
        or not table.gap
        or not table.reference
        or table.reference[1] != original
        or any((grid.get("source") or {}).get(k) != state[k] for k in ("stream", "epoch", "seq", "ms"))
        or table.last_fragment != fragment(state, grid)
    ):
        return None
    return dict(state, objects=current), stamp
