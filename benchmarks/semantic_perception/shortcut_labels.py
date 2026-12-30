"""Locate a single visible shortcut label. This does not authorize a key press."""

from itertools import combinations
from math import isfinite
import re

import cv2 as cv
import numpy as np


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


def _contains(outer, inner):
    return outer[0] <= inner[0] < inner[2] <= outer[2] and outer[1] <= inner[1] < inner[3] <= outer[3]


def _touches(a, b):
    return min(a[2], b[2]) > max(a[0], b[0]) and min(a[3], b[3]) > max(a[1], b[1])


def _crop(image, box):
    x, y, r, b = box
    return image[y:b, x:r]


def _ink_groups(image, box):
    """Require one dominant internal gutter and two complete, aligned groups of strokes."""
    x, y, r, b = box
    edge = cv.Canny(_crop(image, box), 60, 160)
    columns = np.flatnonzero(edge.any(axis=0))
    if len(columns) < 3 or columns[0] == 0 or columns[-1] == r - x - 1 or edge[[0, -1]].any():
        return None
    gaps = np.diff(columns) - 1
    i = int(gaps.argmax())
    if gaps[i] < 0.4 * (b - y) or gaps[i] < 3 * np.partition(gaps, -2)[-2]:
        return None
    groups = []
    for start, end in ((columns[0], columns[i]), (columns[i + 1], columns[-1])):
        part = edge[:, start : end + 1]
        _, top, w, h = cv.boundingRect(part)
        crossings = np.count_nonzero(np.diff(part > 0, axis=1), axis=1)
        if h < 0.35 * (b - y) or w < h or cv.countNonZero(part) < 3 * h or crossings.max() < 6:
            return None
        groups.append((x + start, y + top, x + end + 1, y + top + h))
    return groups if _same_line(*groups) else None


class SplitLabelProof:
    """Resolve overlapping OCR crops of a single explicitly paired spoken shortcut.

    A split observation and two subsequent joined observations must each be
    direct receipts. Keep only a local patch, never an action or a decision.
    """

    @classmethod
    def build(cls, bindings, instructions):
        pairs = [(e["visible"], e["key"]) for e in bindings if e.get("heard") and e.get("visible")]
        if len(pairs) != 1:
            return None
        title, key = pairs[0]
        if not re.fullmatch(r"\w+", title) or not re.fullmatch(r"\w+", key):
            return None
        if sum(_norm(e["visible"]) == _norm(title) or _norm(e["key"]) == _norm(key) for e in bindings) != 1:
            return None
        if len(re.findall(rf"\b{re.escape(key)}\b", instructions, re.I)) != 1:
            return None
        pair = (
            rf"(?:^|[.!?\n])\s*(?:\d+[.)]\s*)?(?:press|hit|tap)\s+{re.escape(key)}\s+or\s+"
            rf"(?:click|select|tap)\s+{re.escape(title)}(?:\s+(?:immediately|instantly))?"
            r"(?:\s+when\s+[\w ]+)?(?=[.!?\n]|$)"
        )
        clause = re.search(pair, instructions, re.I)
        if clause and not re.search(r"\b(?:no|not|never|unless|except|but|instead|if)\b", clause[0], re.I):
            return cls(_norm(title), key, instructions)
        return None

    def __init__(self, title, key, instructions):
        self.title, self.key, self.instructions = title, key, instructions
        self.full = title + " " + _norm(key)
        self.pending = self.last = self.split = self.current = self.pair = None

    def submit(self, sample, accepted, raw):
        # Delivered before observe on the same tick. Raw rows can only veto.
        self.pending = sample, accepted, raw

    def observe(self, image, state):
        pending = self.pending
        prior = self.last
        self._observe(image, state)
        if self.split and not self.joined and self.split[1]["status"] == "observed":
            if not prior or self.start == state["seq"]:
                self.pair = None
            self.pair = self._recheck_words(state, image, pending)
            if self.pair and self.pair[2] >= 2:
                self.current = self._resolve(state["objects"])
        else:
            self.pair = None

    def _observe(self, image, state):
        pending, self.pending, self.current = self.pending, None, None
        if image is None or state.get("reset") or state.get("phase") == "baseline":
            self.last = self.split = None
            return
        seq, ms = state["seq"], state["ms"]
        scope = state["stream"], state["epoch"], image.shape
        if self.last is None or self.last[:2] != (scope, seq - 1) or not 0 < ms - self.last[2] <= 250:
            self.split = None
            self.start = seq
        self.last = scope, seq, ms
        if self.split and (
            not 0 <= ms - self.split_ms <= 3500 or not np.array_equal(_crop(image, self.box), self.patch)
        ):
            self.split = None
        if pending:
            sample, accepted, raw = pending
            if (
                (sample.stream, sample.epoch, sample.image.shape) != scope
                or not self.start <= sample.seq <= seq
                or not 0 <= ms - sample.ms <= 3500
                or not self._update(image, sample, accepted, raw)
            ):
                self.split = None
        if self.split and self.split[1]["status"] == "tracked":
            # A stale, clipped caption may veto the union, but can never
            # supply the label. Require that exact rival on every frame.
            word = self.split[0]
            old = [o for o in state["objects"] if self._possible_initial(o, word)]
            if len(old) != 1 or not _box(old[0]):
                self.split = None
                return
            obj = old[0]
            stamp = _reading(obj).get("ms")
            signature = obj.get("id"), tuple(obj["box"]), _seq(obj), stamp, obj.get("since"), obj.get("text")
            if (
                obj.get("id") is None or obj.get("status") != "observed"
                or "visual" in obj.get("evidence", {}) or not 0 <= _seq(obj) < _seq(word)
                or type(stamp) not in (float, int) or not 0 <= stamp < self.split_ms
                or self.fragment is not None and self.fragment != signature
            ):
                self.split = None
                return
            self.fragment = signature
        if self.split and self.count >= 2:
            self.current = self._resolve(state["objects"])

    def _update(self, image, sample, accepted, raw):
        def related(row):
            text = _norm(row.get("text") or "")
            return text in (self.title, _norm(self.key), self.full)

        rows = [o for o in accepted if related(o)]
        if any(
            not _box(o)
            or not all(type(i) is int for i in o["box"])
            or not _contains((0, 0, image.shape[1], image.shape[0]), o["box"])
            or _reading(o) != dict(seq=sample.seq, ms=sample.ms)
            or "visual" in o["evidence"]
            or o.get("id") is None
            or type(o.get("since")) is not int
            or not 0 <= o["since"] <= sample.seq
            for o in rows
        ):
            return False
        words = [o for o in rows if o["text"].casefold() == self.title and o.get("status") == "tracked"]
        keys = [o for o in rows if o["text"] == self.key and o.get("status") in ("observed", "tracked")]
        if len(rows) == 2 and len(words) == len(keys) == 1:
            word, key = words[0], keys[0]
            a, b = word["box"], key["box"]
            detached = key["status"] == "tracked"
            if word["id"] == key["id"]:
                return False
            if detached:
                if (
                    not _same_line(a, b) or not a[2] < b[0] or max(word["since"], key["since"]) >= sample.seq
                    or len(self.key) < 3 or not self.key[0].isupper() or not word["text"][-1].islower()
                ):
                    return False
            elif not a[0] < b[0] < a[2] < b[2]:
                return False
            box = a[0], min(a[1], b[1]), b[2], max(a[3], b[3])
            patch = _crop(sample.image, box)
            groups = _ink_groups(sample.image, box)
            if not groups or not np.array_equal(_crop(image, box), patch):
                return False
            left, right = groups
            if not _contains(a, left) or not _contains(b, right) or a[2] >= right[0]:
                return False
            if b[0] < left[2] - (left[2] - left[0]) / len(self.title):
                return False
            if detached:
                for obj, ink, other in ((word, left, right), (key, right, left)):
                    direct = [o for o in raw if o.get("text") == obj["text"]]
                    if len(direct) != 1 or not (crop := _box(direct[0])) or not _contains(crop, ink) or _touches(crop, other):
                        return False
                self.fragment = None
            self.box, self.patch, self.groups = box, patch.copy(), groups
            self.split, self.split_ms = (word, key), sample.ms
            self.count, self.joined = 0, None
        elif self.split and len(rows) == 1 and rows[0]["text"].casefold() == self.full:
            obj, box = rows[0], rows[0]["box"]
            if (
                obj.get("status") != "observed"
                or sample.seq <= self.latest
                or sample.ms <= self.latest_ms
                or not _contains(box, self.box)
                or _ink_groups(sample.image, box) != self.groups
                or not np.array_equal(_crop(sample.image, box), _crop(image, box))
                or (self.joined and (self.joined["id"], self.joined["box"]) != (obj["id"], box))
            ):
                return False
            self.box, self.patch = box, _crop(sample.image, box).copy()
            self.count, self.joined = self.count + 1, obj
        else:
            return False
        nearby = [o for o in raw if related(o) or not _box(o) or _touches(o["box"], self.box)]
        self.latest, self.latest_ms = sample.seq, sample.ms
        return sorted((o.get("text") or "").casefold() for o in nearby) == sorted(o["text"].casefold() for o in rows)

    def _check_words(self, objects, *, delivery=False):
        """Only reconcile an earlier OCR-only union with the two same-site words."""
        title, key = self.split
        if key["status"] != "observed":
            return None
        seen, joined, older = {}, [], []
        for obj in objects:
            if not obj.get("text"):
                continue
            box = _box(obj)
            ident = obj.get("id")
            if not box or ident is None or ident in seen:
                return None
            seen[ident] = obj
            if ident in (title["id"], key["id"]):
                continue
            wide = obj["text"] == title["text"] + " " + self.key
            tight = obj["text"] == self.key
            if not wide and not tight:
                text = _norm(obj["text"])
                if _touches(box, self.box) or text == self.title or text.startswith(self.title + " "):
                    return None
                continue
            stamp = _reading(obj).get("ms")
            if (
                not 0 <= _seq(obj) < _seq(title)
                or type(stamp) not in (int, float)
                or not 0 <= stamp < self.split_ms
                or set(obj.get("evidence", {})) != {"text"}
                or type(obj.get("since")) is not int
                or not 0 <= obj["since"] <= _seq(obj)
                or obj.get("text_projection")
                or obj.get("text_rows")
            ):
                return None
            if wide:
                if obj.get("status") != "observed" or not _contains(box, self.box):
                    return None
                joined.append(obj)
            else:
                if obj.get("status") != "tracked" or not _contains(box, self.groups[1]) or box[0] <= self.groups[0][2]:
                    return None
                older.append(obj)
        if len(joined) != 1 or len(older) > 1:
            return None
        whole = joined[0]["box"]
        if not all(type(i) is int for i in whole) or any(not _contains(whole, o["box"]) for o in older):
            return None
        if max(abs(a - b) for a, b in zip(self.box, whole, strict=True)) > (self.box[3] - self.box[1]) / 2:
            return None
        for row in self.split:
            live = seen.get(row["id"])
            if (
                not live
                or live.get("text_rows")
                or live.get("text_projection")
                or any(live.get(k) != row.get(k) for k in ("text", "box", "status", "since"))
            ):
                return None
            if live.get("evidence") != row.get("evidence"):
                # An accepted batch may first become visible at the next feed.
                # Accept an older snapshot for staging only, never for resolution.
                if (
                    not delivery
                    or set(live.get("evidence", {})) != {"text"}
                    or not 0 <= _seq(live) < _seq(row)
                    or not 0 <= _reading(live).get("ms", -1) < self.split_ms
                ):
                    return None
        signature = tuple(
            (
                o["id"],
                o["since"],
                o["status"],
                o["text"],
                tuple(o["box"]),
                None if i < 2 else (_seq(o), _reading(o)["ms"]),
            )
            for i, o in enumerate([title, key, *joined, *older])
        )
        return signature, seen[title["id"]], tuple(whole)

    def _recheck_words(self, state, image, pending):
        current = self._check_words(state["objects"], delivery=pending is not None)
        if not current:
            return None
        sig, title, outer = current
        if not _contains((0, 0, image.shape[1], image.shape[0]), outer):
            return None
        crop = _crop(image, outer)
        valid = self.pair and self.pair[0] == sig and np.array_equal(self.pair[1], crop)
        count = self.pair[2] if valid else 0
        if pending:
            sample, _, raw = pending
            if (
                valid
                and (sample.seq <= self.pair[3] or sample.ms <= self.pair[4])
                or _ink_groups(sample.image, outer) != self.groups
                or not np.array_equal(crop, _crop(sample.image, outer))
            ):
                return None
            for obj, ink in zip(self.split, self.groups, strict=True):
                direct = [o for o in raw if o.get("text") == obj["text"]]
                if (
                    len(direct) != 1
                    or not (box := _box(direct[0]))
                    or not _contains(box, ink)
                    or not _contains(outer, box)
                ):
                    return None
            if any(
                not _box(r) or (_touches(r["box"], outer) and r["text"] not in (title["text"], self.key)) for r in raw
            ):
                return None
            return sig, crop.copy(), count + 1, sample.seq, sample.ms
        return self.pair if valid else None

    def _resolve(self, objects):
        if self.joined is None:
            current = self._check_words(objects)
            return current[1] if current and self.pair and self.pair[2] >= 2 and current[0] == self.pair[0] else None
        source = (*self.split, self.joined)
        expected = {o["id"]: o for o in source}
        if len(expected) != len(source):
            return None
        seen = set()
        result, extras = None, []
        for obj in objects:
            if obj.get("id") in seen:
                return None
            seen.add(obj.get("id"))
            if obj.get("id") in expected:
                original = expected.pop(obj["id"])
                if any(obj.get(k) != original.get(k) for k in ("text", "box", "status", "evidence", "since")):
                    return None
                if original is self.joined:
                    result = obj
            elif obj.get("text") and (not _box(obj) or _touches(obj["box"], self.box)):
                extras.append(obj)
            elif (text := _norm(obj.get("text") or "")) in (self.title, _norm(self.key)) or text.startswith(
                self.title + " "
            ):
                return None
        if expected:
            return None
        if self.split[1]["status"] == "tracked":
            if len(extras) != 1 or not self._initial_only(extras[0]):
                return None
            # All original uniqueness and spatial checks must independently
            # accept the two live words after accounting for the old crop.
            rest = [o for o in objects if o is not extras[0]]
            if match_label(rest, self.title, self.key, self.instructions) is not result:
                return None
        elif extras and not self._old_overprint(extras):
            return None
        return result

    def _possible_initial(self, obj, word):
        # Different OCR batches can insert a space at a real gutter.
        # Keep the exact spelling in the signature across all live frames.
        return obj.get("text") in (word["text"] + self.key[0], word["text"] + " " + self.key[0])

    def _initial_only(self, old):
        """Only an older, OCR-only crop ending inside the first isolated ink run."""
        box = _box(old)
        if (
            not box or old.get("status") != "observed" or "visual" in old.get("evidence", {})
            or (old.get("id"), tuple(box), _seq(old), _reading(old).get("ms"), old.get("since"), old.get("text"))
            != self.fragment
            or not self._possible_initial(old, self.split[0])
            or " " + _norm(old["text"]) + " " in " " + _norm(self.instructions) + " "
        ):
            return False
        left, right = self.groups
        if not _contains(self.box, box) or not _same_line(self.box, box) or not _contains(box, left):
            return False
        glyph = (right[2] - right[0]) / len(self.key)
        if not 0.5 * glyph <= box[2] - right[0] <= glyph:
            return False
        columns = cv.Canny(self.patch, 60, 160).any(axis=0)
        run = columns[right[0] - self.box[0] : right[2] - self.box[0]]
        gaps = np.flatnonzero(~run)
        return bool(len(gaps) and box[2] - right[0] <= gaps[0] <= 1.5 * glyph)

    def _old_overprint(self, extras):
        """A tight older key track may also have lent its first glyph to the title."""
        old = [o for o in extras if o.get("status") == "tracked" and o["text"] == self.key]
        if len(old) != 1 or len(extras) > 2:
            return False
        key = old[0]
        left, right = self.groups
        if (
            any("visual" in o.get("evidence", {}) or not 0 <= _seq(o) < _seq(self.split[0]) for o in extras)
            or not _contains(self.box, key["box"])
            or not _contains(key["box"], right)
            or key["box"][0] <= left[2]
        ):
            return False
        if len(extras) == 1:
            return True
        other = next(o for o in extras if o is not key)
        box = other["box"]
        glyph = (right[2] - right[0]) / len(self.key)
        return (
            other.get("status") == "observed"
            and _reading(key) == _reading(other)
            and other["text"].casefold() == self.title + " " + self.key[0].casefold()
            and " " + _norm(other["text"]) + " " not in " " + _norm(self.instructions) + " "
            and _contains(self.box, box)
            and _contains(box, left)
            and 0.5 * glyph <= box[2] - right[0] <= glyph
        )


def match_label(objects, visible, key, instructions, *, proof=None):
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
        original = _merged_reading(matches, visible, full, legends, other)
        if (
            original is None
            and proof
            and proof.current is not None
            and (visible, key, instructions) == (proof.title, proof.key, proof.instructions)
            and proof._resolve(objects) is proof.current
        ):
            return proof.current
        return original
    if any(o.get("status") in ("missing", "ambiguous", "reappeared") for o, _ in matches):
        return None
    # A different label occupying the same crop may be a correction or a
    # changed control. A stale matching caption cannot settle the conflict.
    if any(
        _same_crop(_box(o), _box(rival))
        or (_norm(rival["text"]).startswith(full+" ") and _box(o) and _box(rival) and _touches(o["box"],rival["box"]))
        for o, _ in matches for rival in other
    ):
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
