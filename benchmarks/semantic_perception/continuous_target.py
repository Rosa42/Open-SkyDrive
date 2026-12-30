"""Resolve one moving text-bearing region from current, caller-approved evidence.

The caller supplies a finalized, active request or an empty string if there
is no speech. In addition to explicit exclusions, reject contradictory or
qualified directions. Recheck identity and freshness on every observation.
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


_RELEASE = re.compile(
    r"\b(?:let (?:it )?go|release|cancel|abort|stop|discontinue|unhold|drop|hold off|"
    r"hands off|never mind|nevermind|forget it|uncover|unhide)\b"
)
_QUALIFIED = re.compile(
    r"\b(?:not|no|never|neither|nor|none|cannot|dont|cant|wont|avoid|ignore|exclude|except|excepting|"
    r"without|unless|if|provided|when|whenever|until|before|after|but|wait|pause|later|"
    r"actually|instead|rather|correction|sorry|wrong|i mean|scratch that|change|switch|"
    r"and|or|either|both|plus|also|all|each|then|as well as)\b"
)


def _independent_stop(text):
    """A standalone cancellation need not repeat the target's name."""
    line = re.sub(r"^(?:please|kindly|now) ", "", _normalize(text))
    return bool(_RELEASE.match(line) or re.match(
        r"^(?:wait|pause|(?:do not|don t|dont|never) (?:continue|hold|follow|track|press))\b", line,
    ))


def _unsafe(text, name, *, directive=False):
    # An approved multiword label can itself contain a conjunction. Check
    # the language around that exact label, including any second mention.
    line = _normalize(text)
    before, found, after = (" " + line + " ").partition(" " + name + " ")
    context = before + " " + after
    raw = unicodedata.normalize("NFKC", text).casefold()
    if not found or _RELEASE.search(line) or _QUALIFIED.search(context) or re.search(r"n['’]t\b", raw):
        return True
    if directive:
        # An unrecognised second name is not removed by vocabulary filtering.
        if re.search(r"[?;,&+/]|[.!]\s+\w", raw) or _hits(context, (name,)):
            return True
        if after.strip() not in ("", "please", "now", "right now"):
            return True
    return False


def request_veto(request, labels, *, excluded=()):
    """Latch a rejected speech final at the caller, even after its text expires.

    Empty text represents screen-only operation. A missing or interrupted
    speech final must be handled separately by the stream owner.
    """
    if not isinstance(request, str):
        return True
    if not request.strip():
        return False
    allowed, forbidden = _phrases(labels), _phrases(excluded)
    hits = _hits(request, allowed.keys() | forbidden.keys())
    return (
        len(hits) != 1
        or bool(hits & forbidden.keys())
        or _unsafe(request, next(iter(hits)), directive=True)
    )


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
    evidence = original["evidence"]
    if _hits(evidence, vocab) != {name} or _unsafe(evidence, name, directive=True):
        return False
    if spoken:
        if not request or request != evidence:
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
            if (not moving or overlap) and _independent_stop(line):
                return False
            if not names:
                continue
            if name in names and (
                obj.get("status") in ("ambiguous", "reappeared")
                or _unsafe(line, name, directive=not moving and not overlap)
            ):
                return False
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
    if request_veto(request, allowed, excluded=forbidden):
        return None

    mobile = []
    static = []
    for obj in state["objects"]:
        status = obj.get("status")
        if status in ("missing", "disappeared", "lost"):
            continue
        lines = [(line, _hits(line, vocabulary)) for line in _lines(obj)]
        if not lines:
            continue
        if status in ("ambiguous", "reappeared"):
            if any(hits or _independent_stop(line) for line, hits in lines):
                return None
            continue
        # A tracked object can pause. MovingText only annotates it after
        # observing actual motion and revalidates its projected rows per frame.
        if status == "moved" or any(obj.get("velocity") or ()) or "moving_text" in obj.get("evidence", {}):
            names = set().union(*(hits for _, hits in lines))
            if names:
                mobile.append((obj, names))
        else:
            if any(_independent_stop(line) for line, _ in lines):
                return None
            static.extend((obj.get("box"), line, hits) for line, hits in lines if hits)
    if not mobile:
        return None
    visible = set().union(*(names for _, names in mobile))
    screen = {}
    for box, line, hits in static:
        if len(hits) != 1 or hits & forbidden.keys():
            return None
        name = next(iter(hits))
        echo = any(name in names and _inside(box, obj.get("box")) for obj, names in mobile)
        if _unsafe(line, name, directive=not echo):
            return None
        if echo:
            continue
        if name not in visible and _normalize(line) != name:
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
    if any(_unsafe(line, name) for line in _lines(obj) if _hits(line, (name,))):
        return None
    if sum(o.get("id") == target for o in state["objects"]) != 1:
        return None
    return dict(
        target=target,
        label=allowed[name],
        source="speech" if speech else "screen",
        evidence=request if speech else screen[name],
    )
