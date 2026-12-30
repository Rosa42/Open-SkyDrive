"""Resolve one moving text-bearing region from current, caller-approved evidence.

The caller supplies a finalized, active request or an empty string if there
is no speech. Exclusions are literal phrases, never inferred here. Recompute
on each observation and verify identity and freshness before using a result.
"""

from __future__ import annotations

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
