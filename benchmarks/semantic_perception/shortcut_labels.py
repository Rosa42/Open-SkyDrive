"""Locate a single visible shortcut label. This does not authorize a key press."""

from itertools import combinations
from math import isfinite
import re


def _norm(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def _box(obj):
    box = obj.get("box")
    if not isinstance(box, (tuple, list)) or len(box) != 4:
        return None
    if not all(isinstance(v, (int, float)) and isfinite(v) for v in box):
        return None
    x, y, r, b = box
    return box if 0 <= x < r and 0 <= y < b else None


def _same_line(a, b):
    return min(a[3], b[3]) - max(a[1], b[1]) >= 0.82 * max(a[3] - a[1], b[3] - b[1])


def _reading(obj):
    evidence = obj.get("evidence")
    info = evidence.get("text") if isinstance(evidence, dict) else None
    return info if isinstance(info, dict) else {}


def _seq(obj):
    seq = _reading(obj).get("seq")
    return seq if type(seq) is int and seq >= 0 else -1


def _same_crop(a, b):
    return bool(
        a
        and b
        and _same_line(a, b)
        and min(a[2], b[2]) - max(a[0], b[0]) >= 0.90 * max(a[2] - a[0], b[2] - b[0])
    )


def _overprinted(label, legend, key):
    """The first letter of a hotkey was recognized in both overlapping crops."""
    a, b = _box(label), _box(legend)
    if not a or not b or not _same_line(a, b) or not a[0] < b[0] < a[2] < b[2]:
        return False
    if any(o.get("status") in ("visual_return", "missing", "ambiguous", "reappeared") for o in (label, legend)):
        return False
    # No joining stale text, adjacent controls or unrelated text on the same line.
    if _seq(label) < 0 or _reading(label) != _reading(legend):
        return False
    if label.get("id") is not None and label["id"] == legend.get("id"):
        return False
    glyph = (b[2] - b[0]) / len(key)
    return 0.5 * glyph <= a[2] - b[0] <= 1.6 * glyph


def _same_site(first, second, caption, full):
    obj, text = first
    other, value = second
    a, b = _box(obj), _box(other)
    if not a or not b or not _same_line(a, b):
        return False
    # Two established, independent tracks are ambiguous even when crossing.
    if obj.get("id") != other.get("id") and all(
        o.get("status") not in (None, "observed", "visual_return") for o in (obj, other)
    ):
        return False
    if text == value:
        return _same_crop(a, b)
    # A label with a shortcut legend can enclose its shorter left-aligned reading.
    # Two different instruction-qualified captions never become aliases.
    order = (caption, None, full)
    if text not in order or value not in order:
        return False
    if order.index(text) > order.index(value):
        a, b = b, a
    height = min(a[3] - a[1], b[3] - b[1])
    return abs(a[0] - b[0]) <= 0.25 * height and a[2] <= b[2] + 0.1 * height and b[0] < a[2]


def match_label(objects, visible, key, instructions):
    """Return the original object or None. Keep text, IDs and evidence untouched."""
    visible = _norm(visible)
    if not visible or not key or visible == _norm(key):
        return None
    full = visible + " " + _norm(key)
    licensed = " " + _norm(instructions) + " "
    matches, fragments, legends, other = [], [], [], []
    for obj in objects:
        raw = (obj.get("text") or "").strip()
        text = _norm(raw)
        if text in (visible, full) or (text.startswith(visible + " ") and " " + text + " " in licensed):
            matches.append((obj, text))
        elif raw == key:
            legends.append(obj)
        elif (
            len(key) >= 3
            and key[0].isupper()
            and raw.endswith(key[0])
            and raw[:-1].rstrip()[-1:].islower()
            and _norm(raw[:-1]) == visible
            and " " + text + " " not in licensed
        ):
            fragments.append(obj)
        elif text:
            other.append(obj)
    for fragment in fragments:
        peers = [o for o in legends if _overprinted(fragment, o, key)]
        if len(peers) > 1:
            return None
        if peers:
            matches.append((fragment, None))
        else:
            other.append(fragment)
    if not matches or any(not _same_site(a, b, visible, full) for a, b in combinations(matches, 2)):
        return None
    if any(o.get("status") in ("missing", "ambiguous", "reappeared") for o, _ in matches):
        return None
    # A different label occupying the same crop may be a correction or a
    # changed control. A stale matching caption cannot settle the conflict.
    if any(_same_crop(_box(o), _box(rival)) for o, _ in matches for rival in other):
        return None
    # Prefer an independently verified visual return, then a complete reading.
    return max(
        matches,
        key=lambda pair: (
            pair[0].get("status") == "visual_return",
            pair[1] is not None,
            _seq(pair[0]),
            pair[1] == visible,
        ),
    )[0]
