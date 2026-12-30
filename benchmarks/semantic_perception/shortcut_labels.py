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
        a and b and _same_line(a, b) and min(a[2], b[2]) - max(a[0], b[0]) >= 0.90 * max(a[2] - a[0], b[2] - b[0])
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


def _repeated_union(word, legend, newest):
    """Require coexisting tracks and independent reads of an identical combined crop."""
    if not all(o.get("status") == "tracked" for o in (word, legend)):
        return False
    if not all(type(o.get("since")) is int and 0 <= o["since"] <= _seq(o) for o in (word, legend, newest)):
        return False
    if max(word["since"], legend["since"]) > min(_seq(word), _seq(legend)):
        return False
    times = [_reading(o).get("ms") for o in (word, legend, newest)]
    if not all(isinstance(t, (float, int)) and isfinite(t) for t in times) or max(times[:2]) >= times[2]:
        return False
    return newest["since"] < _seq(newest) and max(_seq(word), _seq(legend)) < _seq(newest)


def _clipped_legend(rival, newest, caption, legend, word_box):
    """Recognize an older crop of the legend including one trailing caption glyph."""
    parts = _norm(rival["text"]).split()
    if (
        rival.get("status") != "observed"
        or "visual" in rival.get("evidence", {})
        or not 0 <= _seq(rival) < _seq(newest)
        or len(parts) != 2
        or len(parts[0]) != 1
        or parts[0] not in caption[-2:]
        or parts[1] != _norm(legend["text"])
    ):
        return False
    box, combined = _box(rival), _box(newest)
    height = word_box[3] - word_box[1]
    return (
        box is not None
        and _same_line(box, combined)
        and word_box[2] - 0.6 * height <= box[0] < word_box[2]
        and abs(box[2] - combined[2]) <= 0.15 * height
    )


def _merged_reading(matches, caption, full, legends, other):
    """Resolve a larger OCR crop using two earlier, jointly observed words.

    The semantic stream keeps a track for each word and a separate OCR-only
    object for a combined reading. Compare the latter to the *union* of the
    two words. Never collapse two established tracks or guess missing text.
    """
    words = [o for o, text in matches if text == caption]
    joined = [o for o, text in matches if text == full]
    if len(words) != 1 or len(legends) != 1 or not joined or len(matches) != len(joined) + 1:
        return None
    word, legend = words[0], legends[0]
    if any(o.get("status") not in ("observed", "tracked") for o in (word, legend)):
        return None
    if any(o.get("status") != "observed" for o in joined):
        return None
    rows = [word, legend, *joined]
    if any(_seq(o) < 0 or o.get("id") is None or "visual" in o["evidence"] for o in rows):
        return None
    if len({o["id"] for o in rows}) != len(rows):
        return None
    newest = max(joined, key=_seq)
    repeated = _repeated_union(word, legend, newest)
    if _reading(word) != _reading(legend) and not repeated:
        return None
    if _seq(newest) <= _seq(word):
        return None
    earlier, later = _reading(word).get("ms"), _reading(newest).get("ms")
    if earlier is not None or later is not None:
        if not all(isinstance(t, (int, float)) and isfinite(t) for t in (earlier, later)) or later <= earlier:
            return None
    a, b, c = _box(word), _box(legend), _box(newest)
    if not a or not b or not c or not _same_line(a, b):
        return None
    height = min(a[3] - a[1], b[3] - b[1])
    if not -0.1 * height <= b[0] - a[2] <= 1.5 * height:
        return None
    union = (a[0], min(a[1], b[1]), b[2], max(a[3], b[3]))
    # Scale padding by the shared text height. Both ends and the baseline
    # must agree, including when several almost identical crops survive.
    for o in joined:
        crop = _box(o)
        if not _same_crop(crop, c):
            return None
        padding = [union[0] - crop[0], union[1] - crop[1], crop[2] - union[2], crop[3] - union[3]]
        if min(padding) < -0.12 * height or max(padding) > 0.45 * height:
            return None
        if abs(padding[1] - padding[3]) > 0.30 * height:
            return None
    clipped = False
    for rival in other:
        box = _box(rival)
        if not box or (min(c[2], box[2]) > max(c[0], box[0]) and min(c[3], box[3]) > max(c[1], box[1])):
            if clipped or not repeated or not _clipped_legend(rival, newest, caption, legend, a):
                return None
            clipped = True
    return newest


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
    if not matches:
        return None
    if any(not _same_site(a, b, visible, full) for a, b in combinations(matches, 2)):
        return _merged_reading(matches, visible, full, legends, other)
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
