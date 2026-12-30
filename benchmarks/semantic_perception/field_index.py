"""Readback for one newly legible, redundant row number in a stable named table.

This guard never fills in an address or returns a number to a caller.
"""

from __future__ import annotations


def _panel(signature, headers, state, read, *, allow_missing):
    rows = {}
    for key, labels, cols, row, _ in signature:
        if (
            len(labels) != 2
            or not labels[1]
            or labels[1] != key[0]
            or len(cols) != 2
            or not all(cols)
            or cols[1] != key[1]
            or rows.setdefault(row, labels) != labels
        ):
            return None
    if len(rows) < 3 or max(rows) - min(rows) + 1 != len(rows):
        return None
    descriptors, offsets, absent, stamps, ids = [], set(), [], set(), set()
    for row, (label, name) in sorted(rows.items()):
        pair = sorted((c, cell) for (r, c), cell in headers.items() if row == r)
        if len(pair) != 2 or pair[1][0] != pair[0][0] + 1:
            return None
        (_, number), (_, title) = pair
        if title["text"] != name or number["text"] != label or not any(c.isalpha() for c in name):
            return None
        if label:
            if not label.isascii() or not label.isdecimal() or len(label) > 9 or label != str(int(label)):
                return None
            offsets.add(int(label) - row)
        elif allow_missing and number.get("ink") and not number["ambiguous"] and not number.get("text_ids"):
            absent.append(row)
        else:
            return None
        for c, cell in pair:
            descriptors.append((row, c, tuple(cell["box"]), name))
            if cell["text"]:
                stamp = read(state, cell)
                if not stamp or cell["text_ids"][0] in ids:
                    return None
                stamps.add(stamp)
                ids.add(cell["text_ids"][0])
    if len(offsets) != 1 or len(stamps) != 1 or len(absent) != int(allow_missing):
        return None
    return tuple(descriptors), offsets.pop(), absent, stamps.pop()


def capture(signature, headers, state, read, target_row):
    result = _panel(signature, headers, state, read, allow_missing=True)
    if not result or target_row in result[2]:
        return None
    return result[0], result[1], result[2][0]


def restored(guard, before, after, headers, state, read, target):
    if not guard or len(before) != len(after):
        return None
    layout, offset, row = guard
    for old, new in zip(before, after):
        if old[3] != row:
            if old != new:
                return None
        elif old[0] != new[0] or old[2:] != new[2:] or old[1][1:] != new[1][1:]:
            return None
    result = _panel(after, headers, state, read, allow_missing=False)
    if not result or result[:2] != (layout, offset) or result[3] != read(state, target):
        return None
    return headers[row, layout[0][1]]
