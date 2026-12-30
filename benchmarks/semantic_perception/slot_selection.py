"""Independent visual evidence for an expanded member inside a new selection outline."""

import cv2 as cv
import numpy as np

from freefall.perception.symbol_memory import _describe, _score, propose_symbols


def _scale(box):
    return min(box[2] - box[0], box[3] - box[1])


def _aligned(old, new):
    return all(abs(sum(old[i::2]) - sum(new[i::2])) <= 0.08 * _scale(old) for i in (0, 1))


def _crop(image, box, margin):
    x, y, r, b = box
    a, t = max(0, x - margin), max(0, y - margin)
    return a, t, image[t : b + margin, a : r + margin]


def _region(image, members):
    bounds = [f(box[i] for box in members) for i, f in enumerate((min, min, max, max))]
    return _crop(image, bounds, round(1.5 * max(map(_scale, members))))


def stable(prior, image, members):
    """Changes between or just outside old members can introduce a competitor."""
    delta = cv.absdiff(_region(prior, members)[2], _region(image, members)[2])
    return (delta.max(axis=2) > 38).sum() <= 0.04 * min(map(_scale, members)) ** 2


def _identities(initial, image, members, selected, gallery=None):
    """Redetect the group and require mutual, unambiguous nearest matches."""
    sizes = list(map(_scale, members))
    lo, hi = min(sizes) * 0.7, max(sizes) * 1.4
    x, y, region = _region(image, members)
    icons = [(x + a, y + t, x + b, y + d) for a, t, b, d in propose_symbols(region) if lo <= min(b - a, d - t) <= hi]
    if len(icons) != len(members) or len(icons) < (1 if gallery else 2):
        return False
    reference, originals, ids = gallery or (initial, members, range(len(members)))
    if len(originals) < 2 or len(ids) != len(members):
        return False
    old = [_describe(reference, b) for b in originals]
    new = [_describe(image, b) for b in icons]
    if any(value is None for value in old + new):
        return False
    scores = np.array([[_score(a, b) for b in new] for a in old])
    for i, box in zip(ids, members, strict=True):
        j = int(scores[i].argmax())
        runner = np.delete(scores[:, j], i).max()
        if len(icons) > 1:
            runner = max(runner, np.delete(scores[i], j).max())
        if scores[i, j] < 0.85 or scores[i, j] - runner < 0.15 or not _aligned(box, icons[j]):
            return False
        ratio = _scale(icons[j]) / _scale(box)
        if not (1.04 <= ratio <= 1.35 if i == ids[selected] else 0.85 <= ratio <= 1.15):
            return False
    return True


def _outline(before, image, source):
    """Look for a newly closed, centered frame with a visible interior."""
    size = _scale(source)
    pad = round(size * 0.35)
    x, y, prior = _crop(before, source, pad)
    _, _, now = _crop(image, source, pad)
    mask = (cv.absdiff(prior, now).max(axis=2) > 76).astype(np.uint8)
    contours, hierarchy = cv.findContours(mask, cv.RETR_TREE, cv.CHAIN_APPROX_SIMPLE)
    matches = []
    for i, contour in enumerate(contours):
        a, t, w, h = cv.boundingRect(contour)
        candidate = (x + a, y + t, x + a + w, y + t + h)
        if not _aligned(source, candidate) or not 1.08 * size <= min(w, h) <= max(w, h) <= 1.4 * size:
            continue
        if cv.contourArea(contour) < 0.65 * w * h:
            continue
        if any(
            hierarchy[0, j, 3] == i
            and cv.contourArea(hole) >= 0.35 * size**2
            and cv.pointPolygonTest(hole, (a + w / 2, t + h / 2), False) > 0
            for j, hole in enumerate(contours)
        ):
            matches.append(candidate)
    return matches[0] if len(matches) == 1 else None


def _inset(before, source):
    """Locate one independent interior from pre-action edges, without looking at the response."""
    x, y, r, b = source
    size = _scale(source)
    left, top, part = _crop(before, source, round(0.15 * size))
    evidence = []
    kernel = np.ones((3, 3), np.uint8)
    for plane in cv.split(part):
        edges = cv.Canny(cv.GaussianBlur(plane, (5, 5), 1.0), 20, 55)
        edges = cv.morphologyEx(edges, cv.MORPH_CLOSE, kernel)
        candidates = []
        for contour in cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            a, t, w, h = cv.boundingRect(contour)
            bounds = left + a, top + t, left + a + w, top + t + h
            gaps = bounds[0] - x, bounds[1] - y, r - bounds[2], b - bounds[3]
            if (
                min(gaps) < 2 or max(gaps) > 0.15 * size or max(gaps) - min(gaps) > 0.06 * size
                or not _aligned(source, bounds) or cv.contourArea(contour) < 0.65 * w * h
                or cv.pointPolygonTest(contour, (a + w / 2, t + h / 2), False) <= 0
            ):
                continue
            candidates.append(bounds)
        if candidates:
            # Two sides of the same one-pixel edge may produce duplicate contours.
            if np.ptp(candidates, axis=0).max() > 1:
                return None
            evidence.append(np.median(candidates, axis=0))
    if len(evidence) < 2 or np.ptp(evidence, axis=0).max() > 0.04 * size:
        return None
    return tuple(round(float(v)) for v in np.median(evidence, axis=0))


def _same_body(before, source, image, inner):
    """Bound the scale-normalized residual; descriptors are checked separately."""
    x, y, r, b = source
    i, j, s, h = inner
    body = cv.resize(image[j:h, i:s], (r - x, b - y), interpolation=cv.INTER_LINEAR)
    change = cv.absdiff(before[y:b, x:r], body).max(axis=2)
    margin = max(1, round(0.16 * _scale(source)))
    return (change[margin:-margin, margin:-margin] > 38).mean() <= 0.075


def registered(before, image, source, outline):
    """Require unchanged inner content after scaling and a genuinely new outer mark."""
    x, y, r, b = source
    l, t, u, v = outline
    aligned = cv.resize(image[t:v, l:u], (r - x, b - y), interpolation=cv.INTER_LINEAR)
    delta = cv.absdiff(before[y:b, x:r], aligned).max(axis=2)
    margin = max(1, round(0.16 * _scale(source)))
    core = delta[margin:-margin, margin:-margin]
    if (delta > 76).mean() < 0.10:
        return False
    if (core > 38).mean() <= 0.10:
        return True
    # The selection frame may have its own padding. Register only to
    # an independently re-detected, concentric, enlarged symbol. The
    # outline must still be new relative to this particular observation.
    if outline != _outline(before, image, source):
        return False
    size = _scale(source)
    a, d, region = _crop(image, outline, round(0.75 * size))
    found = [
        (a + i, d + j, a + s, d + h)
        for i, j, s, h in propose_symbols(region)
        if _scale((i, j, s, h)) >= 0.7 * size and l < a + (i + s) / 2 < u and t < d + (j + h) / 2 < v
    ]
    if len(found) != 1:
        return False
    inner = found[0]
    gaps = inner[0] - l, inner[1] - t, u - inner[2], v - inner[3]
    if (
        not _aligned(source, inner) or not _aligned(outline, inner)
        or not 1.04 * size <= _scale(inner) <= 1.35 * size
        or min(gaps) < 2 or max(gaps) > 0.15 * size or max(gaps) - min(gaps) > 0.06 * size
    ):
        return False
    original, measured = _describe(before, source), _describe(image, inner)
    if original is None or measured is None:
        return False
    similarity = _score(original, measured)
    if similarity >= 0.90 and _same_body(before, source, image, inner):
        return True
    if similarity < 0.85:
        return False
    # Some controls had a narrow rim even before the new outline appeared.
    # Its measured inner edge supplies a second, independent scale reference.
    inset = _inset(before, source)
    if not inset or not _aligned(inset, inner):
        return False
    if not 1.04 * _scale(inset) <= _scale(inner) <= 1.35 * _scale(inset):
        return False
    body = _describe(before, inset)
    return body is not None and _score(body, measured) >= 0.90 and _same_body(before, inset, image, inner)


def observe(initial, before, image, members, selected, *, gallery=None):
    source = members[selected]
    outline = _outline(before, image, source)
    if not outline or not all(registered(old, image, source, outline) for old in (initial, before)):
        return None
    if not _identities(initial, image, members, selected, gallery):
        return None
    # A glow can overlap the padding of an adjacent member. It must not
    # affect its core, or any edge outside the measured frame's vicinity.
    l, t, r, b = outline
    edge = round(0.15 * _scale(source))
    for i, box in enumerate(members):
        if i == selected:
            continue
        margin = round(0.12 * _scale(box))
        x, y, prior = _crop(before, box, margin)
        _, _, now = _crop(image, box, margin)
        changed = cv.absdiff(prior, now).max(axis=2) > 38
        _, _, core = _crop(changed, [box[0] - x, box[1] - y, box[2] - x, box[3] - y], -margin)
        if not core.size or core.mean() > 0.04:
            return None
        changed[max(0, t - y - edge) : max(0, b - y + edge), max(0, l - x - edge) : max(0, r - x + edge)] = False
        if changed.mean() > 0.04:
            return None
    return outline
