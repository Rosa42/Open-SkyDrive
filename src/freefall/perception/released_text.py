"""One-shot appearance evidence for a newly visible, independently tracked container.

The caller owns dispatch receipts, speech finality, exclusions and decisions. The
result is a temporary view for that caller. It never enters SemanticStream.
"""

from __future__ import annotations

import re
import unicodedata

import numpy as np

from .moving_text import _coverage, _lines, _locate, _motion


def _words(text):
    if not isinstance(text, str):
        return ""
    return " ".join(re.findall(r"\w+", unicodedata.normalize("NFKC", text).casefold()))


def _fresh(state, now_ms):
    return (
        not state.get("reset")
        and state.get("phase") in ("quiet", "changing")
        and state["ms"] <= now_ms <= state["expires_ms"]
    )


def _shape(image, state):
    return (
        isinstance(image, np.ndarray)
        and image.dtype == np.uint8
        and image.shape == (state["height"], state["width"], 3)
    )


def _scope(state):
    return state["stream"], state["epoch"], state["height"], state["width"]


def _reference(image, state, match):
    items = [obj for obj in state["objects"] if obj["id"] == match["target"]]
    if len(items) != 1:
        return None
    obj = items[0]
    stamp = obj.get("evidence", {}).get("moving_text")
    rows = obj.get("text_rows", ())
    if (
        not stamp
        or obj["status"] not in ("moved", "tracked")
        or not obj["since"] <= stamp["seq"] <= state["seq"]
        or not 0 <= stamp["ms"] <= state["ms"] <= stamp["ms"] + 2500
        or not 2 <= len(rows) <= 8
        or any("confidence" not in row for row in rows)
    ):
        return None
    box = tuple(obj["box"])
    lines = list(_lines(rows, image))
    if len(lines) != len(rows):
        return None
    names = [_words(line.text) for line in lines]
    name = _words(match["label"])
    if not name or name not in names or "" in names or len(set(names)) != len(names):
        return None
    if f" {name} " not in f" {_words(match['evidence'])} ":
        return None
    for i, line in enumerate(lines):
        if _coverage(line.box, box) < 0.92 or any(_coverage(line.box, other.box) for other in lines[:i]):
            return None
    # Test label uniqueness before confirming the remaining independent lines.
    lines.insert(0, lines.pop(names.index(name)))
    return box, lines, stamp.copy()


def _unique(image, state, reference):
    box, lines, _ = reference
    # Include raw proposals, even ones rejected by the temporal association
    # stage. Otherwise a visually identical ambiguous region could be hidden.
    candidates = [r["box"] for r in state["regions"] if _locate(image, lines[0], box, r["box"]) is not None]
    if len(candidates) != 1:
        return None
    current = candidates[0]
    objects = [obj for obj in state["objects"] if obj["box"] == current]
    if len(objects) != 1:
        return None
    obj = objects[0]
    if (
        type(obj["id"]) is not int
        or obj["id"] < 0
        or sum(o["id"] == obj["id"] for o in state["objects"]) != 1
        or obj.get("text")
        or obj.get("text_rows")
        or obj.get("label")
    ):
        return None
    rows = []
    for line in lines:
        rect = _locate(image, line, box, current)
        if not rect or _coverage(rect, current) < 0.92 or any(_coverage(rect, r["box"]) for r in rows):
            return None
        rows.append(dict(text=line.text, box=rect, confidence=line.confidence))
    return obj, rows


class ReleasedText:
    """Single writer, one opportunity per monotonically increasing speech revision."""

    def __init__(self):
        self._revision = -1
        self.clear()

    def clear(self):
        """Drop visual data without allowing the same request to renew itself."""
        self._reference = self._first = self._released = self._match = None

    def remember(self, image, state, match, revision, now_ms):
        """Capture only bound, visible rows at the original authorized press."""
        self.clear()
        if type(revision) is not int or revision <= self._revision or match.get("source") != "speech":
            return False
        self._revision = revision
        if not _fresh(state, now_ms) or not _shape(image, state):
            return False
        self._reference = _reference(image, state, match)
        if not self._reference:
            return False
        self._scope = _scope(state)
        self._start = state["seq"], state["ms"]
        self._match = match.copy()
        return True

    def _valid(self, state, revision, request, now_ms):
        return (
            self._reference is not None
            and type(revision) is int
            and revision == self._revision
            and request == self._match["evidence"]
            and self._scope == _scope(state)
            and _fresh(state, now_ms)
        )

    def release(self, state, revision, request, now_ms):
        """Call only on receipt of a sent release caused by tracker expiry."""
        if (
            not self._valid(state, revision, request, now_ms)
            or self._released
            or state["seq"] <= self._start[0]
            or not 0 < state["ms"] - self._start[1] <= 3250
        ):
            self.clear()
            return False
        self._released = state["seq"], state["ms"]
        return True

    def observe(self, image, state, revision, request, now_ms):
        """Require both immediate successor frames. Failure or completion latches."""
        if not self._released or not self._valid(state, revision, request, now_ms) or not _shape(image, state):
            self.clear()
            return None
        seq, ms = self._released
        previous_ms = self._first[0] if self._first else ms
        if state["seq"] != seq + (2 if self._first else 1) or not 0 < state["ms"] - previous_ms <= 250:
            self.clear()
            return None
        candidate = _unique(image, state, self._reference)
        if not candidate:
            self.clear()
            return None
        obj, rows = candidate
        if obj["id"] == self._match["target"] or obj["since"] != seq + 1:
            self.clear()
            return None
        if not self._first and obj["status"] == "appeared":
            self._first = state["ms"], obj["id"], tuple(obj["box"])
            return None
        first, match, stamp = self._first, self._match, self._reference[2]
        self.clear()
        if (
            not first
            or first[1] != obj["id"]
            or obj["status"] != "moved"
            or not _motion(first[2], obj["box"])
            or _coverage(first[2], obj["box"]) < 0.25
        ):
            return None
        evidence = dict(
            seq=state["seq"], ms=state["ms"], source_seq=stamp["seq"], source_ms=stamp["ms"], first_seq=seq + 1
        )
        updated = dict(obj, text_rows=rows, evidence=dict(obj["evidence"], relocated_text=evidence))
        view = dict(state, objects=[updated if o is obj else o for o in state["objects"]])
        return view, dict(match, target=obj["id"])
