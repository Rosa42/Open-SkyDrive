"""Resolve one moving text-bearing region from current, caller-approved evidence.

The caller supplies a finalized, active request or an empty string if there
is no speech. Exclusions are literal phrases, never inferred here. Recompute
on each observation and verify identity and freshness before using a result.
"""

from __future__ import annotations

from collections import deque
from math import hypot
import re
import unicodedata


def _normalize(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).casefold()
    # Han characters need no spaces. Keep words and numbers whole otherwise.
    return " ".join(re.findall(r"[\u3400-\u9fff]|\d+|[^\W\d_\u3400-\u9fff]+", text))


def _phrases(values):
    if isinstance(values, str):
        values = [values]
    return {token: value for value in values if (token := _normalize(value))}


def _hits(text, vocabulary):
    line = " " + _normalize(text) + " "
    return {name for name in vocabulary if f" {name} " in line}


def _lines(obj):
    # A newer direct OCR line may coexist with the confirmed projected rows.
    rows = [r["text"] for r in obj.get("text_rows", ()) if isinstance(r.get("text"), str)]
    lines = [obj.get("text"), *rows]
    if len(rows) > 1:
        lines.append(" ".join(rows))
    return [s for s in dict.fromkeys(lines) if isinstance(s, str) and s.strip()]


def _inside(inner, outer):
    """Reject a duplicate OCR observation inside a moving region as a separate request."""
    if not inner or not outer:
        return False
    x, y, r, b = inner
    l, t, u, v = outer
    intersection = max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
    return intersection > (r - x) * (b - y) * 0.5


def _overlap(a, b):
    return max(0, min(a[2], b[2]) - max(a[0], b[0])) * max(0, min(a[3], b[3]) - max(a[1], b[1]))


def _area(b):
    return (b[2] - b[0]) * (b[3] - b[1])


def _clearance(state, box, plan, match):
    """Require one independent enclosing contour and check comparable shapes plus named exclusions."""
    w, h = box[2] - box[0], box[3] - box[1]
    shapes = []
    for region in state.get("regions", ()):
        b = region["box"]
        if w / 2 <= b[2] - b[0] <= 2 * w and h / 2 <= b[3] - b[1] <= 2 * h:
            shapes.append(b)
    corroboration = [b for b in shapes if _overlap(b, box) >= 0.65 * (_area(b) + _area(box) - _overlap(b, box))]
    if len(corroboration) != 1:
        return ()
    # Internal contours of the same region do not establish any clearance.
    peers = [b for b in shapes if _overlap(b, corroboration[0]) < 0.9 * _area(b)]
    if not peers:
        return ()
    name = _normalize(match["label"])
    vocabulary = _phrases((*plan["targets"], *plan["avoid"], *plan["release"]))
    for obj in state["objects"]:
        if obj.get("id") == match["target"] and obj.get("status") in ("ambiguous", "reappeared", "lost", "missing"):
            return ()
        names = {item for line in (*_lines(obj), obj.get("label")) for item in _hits(line, vocabulary)}
        if name in names and obj.get("status") in ("ambiguous", "reappeared"):
            return ()
        if names - {name}:
            if not obj.get("box"):
                return ()
            peers.append(obj["box"])
    if any(_overlap(b, box) for b in peers):
        return ()
    return peers


class FollowMotion:
    """One already authorized hold. Returns no permission, target or prediction of a missing box."""

    def __init__(self):
        self._history = deque(maxlen=3)
        self._scope = None

    def update(self, state, tracker, plan, match):
        box = tracker.box
        x, y, r, b = box
        center = (x + r) // 2, (y + b) // 2
        size = r - x, b - y
        seq, ms = state["seq"], state["ms"]
        scope = state["stream"], state["epoch"], match["target"], match["label"], size
        if (
            state.get("reset")
            or state.get("phase") == "baseline"
            or tracker.reason
            or tracker.support < 3
            or (tracker.epoch, tracker.seq, tracker.ms) != (state["epoch"], seq, ms)
            or not (0 <= x < r <= state.get("width", 0) and 0 <= y < b <= state.get("height", 0))
        ):
            self._history.clear()
            return center
        if self._scope != scope or (
            self._history
            and (seq != self._history[-1][0] + 1 or not 0 < ms - self._history[-1][1] <= tracker.max_gap_ms)
        ):
            self._history.clear()
        self._scope = scope
        # Store only measured centers, never a previous pointer adjustment.
        self._history.append((seq, ms, center))
        if len(self._history) != 3:
            return center
        (_, t0, p0), (_, t1, p1), _ = self._history
        previous = [p1[i] - p0[i] for i in range(2)]
        delta = [center[i] - p1[i] for i in range(2)]
        change = [delta[i] - previous[i] * (ms - t1) / (t1 - t0) for i in range(2)]
        if hypot(*change) > 0.25 * hypot(*delta):
            return center
        peers = _clearance(state, box, plan, match)
        if not peers:
            return center
        point = list(center)
        for i, step in enumerate(delta):
            amount = min(abs(step) // 2, size[i] // 10)
            if amount < 2 or step * previous[i] <= 0:
                continue
            # Only move outwards along an axis with every other object beyond
            # the opposite side of the footprint, plus one measured step.
            if step > 0 and all(peer[i + 2] + step <= box[i] for peer in peers):
                point[i] += amount
            if step < 0 and all(peer[i] + step >= box[i + 2] for peer in peers):
                point[i] -= amount
        return tuple(point)


def occluded_request(state, plan, original, box, request):
    """Check an existing request while its original label is obscured.

    No new target may be acquired this way. Identity is supported separately
    by frame-by-frame image registration, never by the request alone.
    """
    if not box or state.get("reset") or state.get("phase") == "baseline":
        return False
    name = _normalize(original["label"])
    labels = _phrases(plan["targets"])
    excluded = _phrases((*plan["release"], *plan["avoid"]))
    vocab = labels.keys() | excluded.keys()
    if name not in labels or name in excluded:
        return False
    spoken = original["source"] == "speech"
    if spoken:
        if not request or request != original["evidence"] or _hits(request, vocab) != {name}:
            return False
    elif request or original["source"] != "screen":
        return False
    repeated = False
    for obj in state["objects"]:
        if obj.get("status") in ("missing", "lost", "disappeared"):
            continue
        moving = (
            obj.get("status") == "moved" or any(obj.get("velocity") or ()) or "moving_text" in obj.get("evidence", {})
        )
        overlap = _inside(obj.get("box"), box) or _inside(box, obj.get("box"))
        for line in _lines(obj):
            names = _hits(line, vocab)
            if not names:
                continue
            if overlap:
                if names != {name}:
                    return False
            elif moving:
                if name in names:
                    return False
            elif names != {name} or obj.get("status") in ("ambiguous", "reappeared"):
                return False
            elif line == original["evidence"]:
                repeated = True
    return spoken or repeated


def locate(state, labels, request="", *, excluded=()):
    """Return one proposal with its literal request evidence, or None on uncertainty.

    A speech request must identify a single permitted label. With no speech,
    use the intersection of static text and current moving labels. Independent
    contradictory requests, multiple matches and excluded targets fail closed.
    """
    if state.get("reset") or state.get("phase") == "baseline" or not isinstance(request, str):
        return None
    allowed = _phrases(labels)
    forbidden = _phrases(excluded)
    if not allowed or not allowed.keys().isdisjoint(forbidden):
        return None
    vocabulary = allowed.keys() | forbidden.keys()
    speech = _hits(request, vocabulary)
    if request.strip() and (len(speech) != 1 or not speech.issubset(allowed)):
        return None

    mobile = []
    static = []
    for obj in state["objects"]:
        status = obj.get("status")
        if status in ("ambiguous", "missing", "reappeared", "disappeared", "lost"):
            continue
        lines = [(line, _hits(line, vocabulary)) for line in _lines(obj)]
        if not lines:
            continue
        # A tracked object can pause. MovingText only annotates it after
        # observing actual motion and revalidates its projected rows per frame.
        if status == "moved" or any(obj.get("velocity") or ()) or "moving_text" in obj.get("evidence", {}):
            names = set().union(*(hits for _, hits in lines))
            if names:
                mobile.append((obj, names))
        else:
            static.extend((obj.get("box"), line, hits) for line, hits in lines if hits)
    if not mobile:
        return None
    visible = set().union(*(names for _, names in mobile))
    screen = {}
    for box, line, hits in static:
        if any(hits & names and _inside(box, obj.get("box")) for obj, names in mobile):
            continue
        if hits & forbidden.keys():
            return None
        for name in hits & visible:
            screen.setdefault(name, line)
    wanted = speech | screen.keys()
    if len(wanted) != 1:
        return None
    name = next(iter(wanted))
    matches = [(obj, names) for obj, names in mobile if name in names]
    if len(matches) != 1:
        return None
    obj, names = matches[0]
    target = obj.get("id")
    if names != {name} or type(target) is not int or target < 0:
        return None
    if sum(o.get("id") == target for o in state["objects"]) != 1:
        return None
    return dict(
        target=target,
        label=allowed[name],
        source="speech" if speech else "screen",
        evidence=request if speech else screen[name],
    )
