"""Bound the planner context without letting static OCR crowd out visual evidence.

The only inputs are current observations, public instructions and ordered
speech. Ranking grants no permission. The caller must still check identity,
freshness, exclusions and scope before proposing or issuing an action.
"""

from __future__ import annotations

from collections import Counter
import math
import re
import unicodedata


def _terms(text):
    """Use word boundaries and adjacent Han characters, without a domain vocabulary."""
    words = re.findall(r"[\u3400-\u9fff]+|[^\W_\u3400-\u9fff]+", unicodedata.normalize("NFKC", text).casefold())
    terms = set()
    for word in words:
        if len(word) > 1 and "\u3400" <= word[0] <= "\u9fff":
            terms.update(word[i : i + 2] for i in range(len(word) - 1))
        else:
            terms.add(word)
    return terms


def _relevance(objects, instructions, speech):
    terms = [_terms((o.get("text") or "") + " " + (o.get("label") or "")) for o in objects]
    frequency = Counter(word for words in terms for word in words)
    queries = [(1.0, _terms(instructions))]
    if isinstance(speech, str):
        speech = [speech]
    if speech:
        queries.append((2.0, _terms(speech[-1])))
    # Shared UI vocabulary casts fewer votes. A long block of OCR cannot win
    # simply by containing many unrelated words.
    weights = {
        term: sum(weight for weight, query in queries if term in query) / math.sqrt(count)
        for term, count in frequency.items()
    }
    return [math.fsum(weights[t] for t in words) / math.sqrt(max(1, len(words))) for words in terms]


def _support(anchor, visual, boxes, areas, centers):
    """Closest enclosing surface for a label, or the closest separate region."""
    x, y, r, b = boxes[anchor]
    cx, cy = centers[anchor]
    enclosing = []
    adjacent = []
    for i in visual:
        if i == anchor:
            continue
        l, t, u, v = boxes[i]
        if l <= x and t <= y and u >= r and v >= b and areas[i] > areas[anchor]:
            enclosing.append(i)
        elif not (l <= cx <= u and t <= cy <= v):
            adjacent.append(i)
    if enclosing:
        return min(enclosing, key=areas.__getitem__)
    if adjacent:
        return min(adjacent, key=lambda i: math.dist(centers[i], centers[anchor]))
    return None


def _spread(indices, centers, areas, limit):
    """Include a broad surface, then separated regions, keeping ties in detector order."""
    candidates = list(indices)
    if not candidates:
        return []
    selected = [max(candidates, key=areas.__getitem__)]
    distances = dict.fromkeys(candidates, math.inf)
    while len(selected) < min(len(candidates), limit):
        last = selected[-1]
        del distances[last]
        for i, d in distances.items():
            distances[i] = min(d, math.dist(centers[i], centers[last]))
        selected.append(max(distances, key=distances.__getitem__))
    return selected


def prioritize(objects, instructions, speech, limit=20):
    """Return an ordered, unmodified subset of current SemanticStream objects.

    Interleave relevant labels, motion, supporting geometry, new detections,
    spatial coverage and other named controls. Empty lanes release their slots.
    A corrected utterance supersedes the previous wording for ranking purposes.
    """
    if type(limit) is not int or limit < 0:
        raise ValueError("expected a nonnegative integer limit")
    if not limit or not objects:
        return []
    boxes = [o["box"] for o in objects]
    centers = [((l + r) * 0.5, (t + b) * 0.5) for l, t, r, b in boxes]
    areas = [(r - l) * (b - t) for l, t, r, b in boxes]
    scores = _relevance(objects, instructions, speech)
    moving = [o.get("status") == "moved" or any(o.get("velocity") or ()) for o in objects]
    new = [o.get("status") in ("appeared", "reappeared") for o in objects]
    order = sorted(range(len(objects)), key=lambda i: (scores[i], moving[i], new[i]), reverse=True)
    relevant = [i for i in order if scores[i] > 0]
    motion = [i for i in order if moving[i]]
    arrivals = [i for i in order if new[i]]
    named = [i for i in order if objects[i].get("text") or objects[i].get("label")]
    visual = [i for i, o in enumerate(objects) if not o.get("text")]
    support = [
        hit for i in relevant[:3] + motion[:2] if (hit := _support(i, visual, boxes, areas, centers)) is not None
    ]
    spread = _spread(visual, centers, areas, limit)
    # A moving region often needs a second moving region for comparison.
    motion_iter = iter(motion)
    lanes = [iter(relevant), motion_iter, iter(support), iter(arrivals), iter(spread), iter(named), motion_iter]
    chosen = {}
    while len(chosen) < min(limit, len(objects)):
        before = len(chosen)
        for lane in lanes:
            candidate = next((i for i in lane if i not in chosen), None)
            if candidate is not None:
                chosen[candidate] = objects[candidate]
            if len(chosen) == limit:
                break
        if before == len(chosen):
            break
    return list(chosen.values())
