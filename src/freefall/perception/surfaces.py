"""Anonymous top edges, gaps and local clusters. No task labels, routes or input authority.

Boxes are half-open XYXY, edge endpoints and cluster centres are source pixels.
Surface boxes cover the tested strip below the edge, not the full shape.
Scores measure visual support, not physical support or traversability. All IDs
are frame-local. A cluster can represent multiple inseparable features.
"""

from __future__ import annotations

from math import hypot, isfinite

import cv2 as cv
import numpy as np

from .visual_change import _validate


def _maximum(image):
    a, b, c = cv.split(image)
    return cv.max(cv.max(a, b), c)


def _edges(im, depth):
    """Look for long cross-channel steps with continuing sides *below* the step."""
    h, w = im.shape[:2]
    smooth = cv.blur(im, (max(3, w // 72) | 1, 1))
    dy = _maximum(cv.absdiff(smooth[2:], smooth[:-2]))
    dx = _maximum(cv.absdiff(im[:, 2:], im[:, :-2]))
    dy = cv.copyMakeBorder(dy, 1, 1, 0, 0, cv.BORDER_CONSTANT)
    dx = cv.copyMakeBorder(dx, 0, 0, 1, 1, cv.BORDER_CONSTANT)
    avg, std = cv.meanStdDev(dy)
    threshold = round(min(60, max(18, avg.item() + 1.3 * std.item())))
    mask = cv.compare(dy, threshold, cv.CMP_GT)
    kernel = (1, max(5, round(w * 0.022)) | 1)
    mask = cv.dilate(mask, np.ones((3, 1), np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones(kernel, np.uint8))
    mask = cv.morphologyEx(mask, cv.MORPH_OPEN, np.ones((1, max(10, w // 24) | 1), np.uint8))
    sides = cv.compare(dx, threshold * 0.7, cv.CMP_GT)
    density = cv.boxFilter(sides, cv.CV_32F, (1, depth), anchor=(0, 0), borderType=cv.BORDER_CONSTANT)
    return dy, mask, sides, density, threshold


def _steps(dy, mask, threshold, depth):
    """Find the median onset across each horizontal run in a three-row band."""
    h, w = dy.shape
    changes = np.diff(np.pad(mask, ((0, 0), (1, 1))), axis=1)
    ys, xs = np.nonzero(changes)
    spans = xs[1::2] - xs[::2]
    ranking = np.argsort(-spans, kind="stable")[:160]
    rows = np.maximum(ys[::2] - 1, 0)
    runs = ranking[(spans[ranking] >= max(10, w // 24)) & (rows[ranking] + depth < h)]
    if not runs.size:
        return ()
    left = xs[::2][runs]
    right = xs[1::2][runs] - 1
    top = rows[runs]
    # For three possible offsets the median is determined by cumulative
    # hit counts, avoiding a separate sort and slice per run.
    columns = np.arange(spans[runs].max()) + left[:, None]
    inside = columns <= right[:, None]
    columns = np.minimum(columns, w - 1)
    strong = dy[top[:, None], columns] > threshold
    first = (strong & inside).sum(axis=1)
    strong |= dy[top[:, None] + 1, columns] > threshold
    second = (strong & inside).sum(axis=1)
    strong |= dy[top[:, None] + 2, columns] > threshold
    hits = (strong & inside).sum(axis=1)
    fraction = hits / spans[runs]
    median = ((2 * first < hits).astype(int) + (2 * first <= hits) + (2 * second < hits) + (2 * second <= hits)) * 0.5
    y = top + np.rint(median).astype(int) + 1
    keep = (fraction >= 0.68) & (y + depth < h)
    return left[keep], right[keep], y[keep], fraction[keep]


def _side(start, y, density, depth, radius):
    offsets = np.arange(-radius, radius + 1)
    x = np.clip(start[:, None] + offsets, 0, density.shape[1] - 1)
    below = density[y[:, None], x]
    above = density[np.maximum(y[:, None] - depth, 0), x]
    above[y < depth] = 0
    best = below - 0.5 * above - 24 * np.abs(offsets) / radius
    idx = (np.arange(len(y)), best.argmax(axis=1))
    support = below[idx] / 255
    return np.where(support < 0.25, start, x[idx]), support, above[idx] / 255


def _refine(im, dy, row, threshold):
    x, y, r, b = row["box"]
    depth = b - y
    # Cross-check the detected sides against a contiguous run of like pixels
    # just inside the shape. This rejects accidental edges in the distance.
    stripe = cv.reduce(im[y + depth // 2 : b], 0, cv.REDUCE_AVG)
    margin = (r - x) // 4
    mean = cv.mean(stripe[:, x + margin : r - margin])[:3]
    tolerance = max(28, 1.8 * threshold)
    mask = cv.inRange(stripe, tuple(m - tolerance for m in mean), tuple(m + tolerance for m in mean))
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((1, max(3, depth // 6) | 1), np.uint8))
    spans = np.flatnonzero(np.diff(np.pad(mask.ravel(), 1))).reshape(-1, 2)
    if not spans.size:
        return False
    overlap = np.minimum(r, spans[:, 1]) - np.maximum(x, spans[:, 0])
    best = overlap.argmax()
    left, right = map(int, spans[best])
    fraction = int(overlap[best]) / max(r - x, right - left)
    if fraction < 0.64:
        return False
    # A thick lip may have two edges. Prefer the first one supported by
    # most of the interior, allowing local holes and interruptions.
    start = max(0, y - depth // 2)
    support = (dy[start : y + 2, left:right] > threshold).mean(axis=1)
    strong = np.flatnonzero(support >= 0.58)
    if len(strong):
        y = start + int(strong[0]) + 1
    # A steep diagonal, or alternating short edges at different heights,
    # can fill the smoothed three-row band without a common step. Check
    # the unsmoothed columns immediately above and below the selected row.
    height = min(y, im.shape[0] - y, max(2, round(depth / 12)))
    if height < 1:
        return False
    above = cv.reduce(im[y - height : y, left:right], 0, cv.REDUCE_AVG)
    below = cv.reduce(im[y : y + height, left:right], 0, cv.REDUCE_AVG)
    step = _maximum(cv.absdiff(above, below))
    coherent = cv.countNonZero(cv.compare(step, threshold, cv.CMP_GT)) / (right - left)
    if coherent < 0.55:
        return False
    row["box"] = [left, y, right, min(im.shape[0], y + depth)]
    row["evidence"]["step"] = round(coherent, 3)
    row["evidence"]["fill"] = round(fraction, 3)
    row["confidence"] = round(0.75 * row["confidence"] + 0.25 * fraction, 3)
    return True


def _surfaces(im):
    h, w = im.shape[:2]
    depth = max(5, round(h * 0.08))
    radius = max(4, round(w * 0.035))
    dy, mask, sides, density, threshold = _edges(im, depth)
    # Each horizontal run is independent. A nearby diagonal can join two shelves
    # into a single contour without continuing either one's upper edge.
    steps = _steps(dy, mask, threshold, depth)
    if not steps:
        return []
    starts, ends, ys, fraction = steps
    if not len(ys):
        return []
    left, dl, ul = _side(starts, ys, density, depth, radius)
    right, dr, ur = _side(ends, ys, density, depth, radius)
    support = np.maximum(dl, dr)
    onset = np.maximum(dl - ul, dr - ur)
    good = (right - left >= max(8, w // 24)) & (support >= 0.48) & (onset >= 0.28)
    rows = []
    for i in np.flatnonzero(good):
        x, r, y = int(left[i]), int(right[i]), int(ys[i])
        continuity = 1 - cv.mean(sides[y : y + depth, x + 1 : r])[0] / 255
        if continuity < 0.65:
            continue
        score = 0.3 * fraction[i] + 0.22 * onset[i] + 0.18 * support[i] + 0.15 * min(dl[i], dr[i]) + 0.15 * continuity
        rows.append(
            dict(
                box=[x, y, r + 1, y + depth],
                confidence=round(float(score), 3),
                evidence=dict(
                    boundary=round(float(fraction[i]), 3),
                    continuity=round(continuity, 3),
                    sides=[round(float(dl[i]), 3), round(float(dr[i]), 3)],
                    onset=round(float(onset[i]), 3),
                ),
            )
        )
    result = []
    for o in sorted(rows, key=lambda r: (-round(r["confidence"], 1), r["box"][1])):
        x, y, r, _ = o["box"]
        if any(
            abs(t - y) < depth * 0.6 and min(r, b) - max(x, a) > 0.65 * min(r - x, b - a)
            for a, t, b, _ in (q["box"] for q in result)
        ):
            continue
        result.append(o)
    return [row for row in result[:24] if _refine(im, dy, row, threshold)]


def _markers(image, box):
    """Compact closed contours straddling the top boundary, in source pixels."""
    x, y, r, b = box
    radius = max(5, (b - y) // 2)
    top = max(0, y - radius)
    roi = image[top : y + radius, x:r]
    scale = min(1, 64 / roi.shape[0])
    if scale < 1:
        roi = cv.resize(roi, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    gray = cv.cvtColor(roi, cv.COLOR_BGR2GRAY)
    edge = cv.Canny(gray, 30, 100)
    contours = cv.findContours(edge, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]
    rows = []
    for c in sorted(contours, key=cv.contourArea, reverse=True)[:96]:
        l, t, w, h = cv.boundingRect(c)
        if not max(4, scale * radius * 0.28) <= min(w, h) <= max(w, h) <= scale * radius:
            continue
        ratio = min(w, h) / max(w, h)
        fill = cv.contourArea(c) / (w * h)
        cy = top + (t + (h - 1) / 2) / scale
        if ratio < 0.7 or fill < 0.49 or abs(cy - y) > 0.85 * h / scale:
            continue
        left = max(0, round(x + l / scale))
        up = max(0, round(top + t / scale))
        right = min(image.shape[1], round(x + (l + w) / scale))
        bottom = min(image.shape[0], round(top + (t + h) / scale))
        center = [(left + right) // 2, (up + bottom) // 2]
        if any(hypot(center[0] - o["center"][0], center[1] - o["center"][1]) < max(w, h) * 0.4 / scale for o in rows):
            continue
        confidence = 0.4 * ratio + 0.4 * min(1, fill / 0.75) + 0.2 * (1 - abs(cy - y) * scale / h)
        rows.append(dict(box=[left, up, right, bottom], center=center, confidence=round(confidence, 3)))
    return sorted(rows, key=lambda m: -m["confidence"])[:8]


def _gaps(surfaces):
    """Pair facing edges in a local horizontal neighbourhood. Keep intervening steps."""
    choices = []
    for a in surfaces:
        x, y, r, b = a["box"]
        for other in surfaces:
            l, t, u, v = other["box"]
            gap = l - r
            if gap <= 0 or abs(y - t) > max(b - y, v - t) + gap * 0.7:
                continue
            # Do not span a third edge between these two heights.
            blocked = False
            uncertain = []
            for middle in surfaces:
                m, n, p, z = middle["box"]
                if min(p, l) <= max(m, r):
                    continue
                if min(t, y) - (z - n) <= n <= max(t, y) + (z - n):
                    if middle["confidence"] + 0.12 < min(a["confidence"], other["confidence"]):
                        uncertain.append(middle["id"])
                        continue
                    blocked = True
                    break
            if blocked:
                continue
            choices.append(
                dict(
                    left_id=a["id"],
                    right_id=other["id"],
                    start=[r - 1, y],
                    end=[l, t],
                    width=gap,
                    dy=t - y,
                    confidence=min(a["confidence"], other["confidence"]),
                    uncertain=uncertain,
                    start_markers=[m for m in a["markers"] if 2 * m["center"][0] >= x + r],
                    end_markers=[m for m in other["markers"] if 2 * m["center"][0] <= l + u],
                )
            )
    return sorted(choices, key=lambda a: (-a["confidence"], a["width"]))[:48]


def _ridge(image, gap):
    """Report a nearly continuous narrow ridge in the horizontal gap.

    Look for local extrema relative to *both* sides of a band. This
    distinguishes a thin stroke of either contrast polarity from a step.
    It is evidence of occupancy, not evidence that a connection succeeded.
    """
    left, y = gap["start"]
    right, z = gap["end"]
    width = right - left - 1
    if width < 8:
        return 0.0
    margin = max(4, round(0.12 * width))
    top = max(0, min(y, z) - width - margin)
    bottom = min(image.shape[0], max(y, z) + round(0.65 * width) + margin + 1)
    crop = image[top:bottom, left + 1 : right]
    scale = min(1, 144 / width)
    if scale < 1:
        crop = cv.resize(crop, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
    h, w = crop.shape[:2]
    border = max(3, round(scale * margin))
    if h <= 2 * border:
        return 0.0
    centre = crop[border : h - border]
    strength = np.zeros_like(centre)
    for d in (border, max(2, border // 2)):
        above = crop[border - d : h - border - d]
        below = crop[border + d : h - border + d]
        high = cv.subtract(centre, cv.max(above, below))
        low = cv.subtract(cv.min(above, below), centre)
        strength = cv.max(strength, cv.max(high, low))
    mask = cv.compare(_maximum(strength), 48, cv.CMP_GT)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    # The ridge may sag into the gap. Near a supporting side, however,
    # features far below the top edge are unrelated to the open space.
    cols = np.arange(w)
    margin = min(0.2 * w, 0.05 * image.shape[0] * scale)
    baseline = (np.linspace(y, z, w) - top) * scale - border
    lower = baseline + margin + np.minimum(cols, w - 1 - cols)
    mask[np.arange(mask.shape[0])[:, None] > lower] = 0
    contours = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    return round(max((cv.boundingRect(c)[2] for c in contours), default=0) / w, 3)


def _cores(mask, box):
    """Resolve joined halos only if compact, similar centres explain most of a box."""
    x, y, w, h = box
    contours = cv.findContours(mask[y : y + h, x : x + w], cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    cores = [cv.boundingRect(c) for c in contours if cv.contourArea(c) >= 0.05 * w * h]
    if len(cores) < 2 or sum(a * b for _, _, a, b in cores) < 0.33 * w * h:
        return [box]
    sizes = [(a, b) for _, _, a, b in cores]
    for axis in zip(*sizes, strict=True):
        if min(axis) < 3 or max(axis) > 1.7 * min(axis):
            return [box]
    return [(x + l, y + t, a, b) for l, t, a, b in cores]


def _small(im, objects, scale):
    """Local chromatic and luminance novelty, independent of absolute colour."""
    h, w = im.shape[:2]
    extent = max(9, round(min(w, h) * 0.065)) | 1
    low = cv.blur(im, (extent, extent))
    a, b, c = cv.split(cv.subtract(im, low, dtype=cv.CV_16S))
    chroma = cv.convertScaleAbs(cv.max(a, cv.max(b, c)) - cv.min(a, cv.min(b, c)))
    light = cv.absdiff(cv.cvtColor(im, cv.COLOR_BGR2GRAY), cv.cvtColor(low, cv.COLOR_BGR2GRAY))
    salience = cv.max(chroma, light)
    avg, std = cv.meanStdDev(salience)
    threshold = round(max(28, min(95, avg.item() + 2 * std.item())))
    mask = cv.compare(salience, threshold, cv.CMP_GT)
    mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
    contours = list(cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0])
    contours.extend(
        cv.findContours(cv.compare(chroma, threshold, cv.CMP_GT), cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)[0]
    )
    boxes = [cv.boundingRect(cnt) for cnt in sorted(contours, key=cv.contourArea, reverse=True)[:256]]
    for o in objects[:128]:
        rect = o.get("box") if isinstance(o, dict) else None
        if not isinstance(rect, (list, tuple)) or len(rect) != 4 or not all(type(k) is int for k in rect):
            continue
        x, y, r, t = (round(a * scale) for a in rect)
        if 0 <= x < r <= w and 0 <= y < t <= h:
            boxes.append((x, y, r - x, t - y))
    core_mask = cv.compare(salience, max(60, threshold * 1.5), cv.CMP_GT)

    def small(box):
        _, _, a, b = box
        return (
            3 <= min(a, b)
            and max(a, b) <= 0.14 * max(h, w)
            and max(a, b) <= 7 * min(a, b)
            and 0.00006 * h * w <= a * b <= 0.012 * h * w
        )

    found = []
    pieces = (candidate for box in dict.fromkeys(boxes) if small(box) for candidate in _cores(core_mask, box))
    for x, y, a, b in dict.fromkeys(pieces):
        if not small((x, y, a, b)):
            continue
        m = mask[y : y + b, x : x + a]
        coverage = cv.countNonZero(m) / (a * b)
        if coverage < 0.24:
            continue
        tone = cv.mean(im[y : y + b, x : x + a], mask=m)[:3]
        strength = cv.mean(salience[y : y + b, x : x + a], mask=m)[0]
        found.append(([x, y, a, b], tone, 0.5 * coverage + 0.5 * min(1, strength / 120)))
    if not found:
        return []
    boxes, tones, scores = zip(*found, strict=True)
    keep = cv.dnn.NMSBoxes(boxes, scores, 0, 0.45, top_k=96)
    rect = np.array(boxes)[keep]
    tone = np.array(tones)[keep]
    spans = rect[:, 2:]
    centers = rect[:, :2] + 0.5 * spans
    d = np.abs(centers[:, None] - centers)
    sizes = np.maximum(spans[:, None], spans)
    close = (d / (sizes + 1)).max(axis=2) < 1.8
    similar = (np.maximum(spans[:, None], spans) / np.minimum(spans[:, None], spans)).max(axis=2) < 2.8
    color = np.abs(tone[:, None] - tone).max(axis=2) < 48
    local = close & similar & color
    adjacent = local.copy()
    # Wider spacing can still describe a group when a third independently
    # detected member corroborates the spacing, scale and appearance.
    horizontal = (d[:, :, 1] < sizes[:, :, 1] * 0.8) & (d[:, :, 0] < sizes[:, :, 0] * 3.25)
    same_size = (sizes / np.minimum(spans[:, None], spans)).max(axis=2) < 1.6
    aligned = horizontal & same_size & color & ~close
    for j in np.flatnonzero(aligned.sum(axis=1) >= 2):
        offsets = centers[:, 0] - centers[j, 0]
        left = np.flatnonzero(aligned[j] & (offsets < 0))
        right = np.flatnonzero(aligned[j] & (offsets > 0))
        if left.size != 1 or right.size != 1:
            continue
        a, b = left.item(), right.item()
        if abs(offsets[a] + offsets[b]) <= 0.25 * min(-offsets[a], offsets[b]) and color[a, b]:
            adjacent[j, a] = adjacent[a, j] = adjacent[j, b] = adjacent[b, j] = True
    unseen = set(range(len(keep)))
    groups = []
    while unseen:
        todo = [min(unseen)]
        comp = []
        while todo:
            j = todo.pop()
            if j not in unseen:
                continue
            unseen.remove(j)
            comp.append(j)
            todo.extend(k for k in np.flatnonzero(adjacent[j]).tolist() if k in unseen)
        members = rect[comp].copy()
        members[:, 2:] += members[:, :2]
        x, y = members[:, :2].min(axis=0).tolist()
        r, b = members[:, 2:].max(axis=0).tolist()
        if r - x > w * 0.28 or b - y > h * 0.28:
            indices = np.ix_(comp, comp)
            if not np.array_equal(adjacent[indices], local[indices]):
                # Keep the original local evidence if a line of more distant
                # features looks like a repeating texture across the scene.
                adjacent[indices] = local[indices]
                unseen.update(comp)
            continue
        score = np.mean([scores[keep[i]] for i in comp])
        confidence = 0.7 * score + 0.3 * (1 - 1 / len(comp))
        groups.append(dict(box=[x, y, r, b], members=members.tolist(), confidence=round(float(confidence), 3)))
    return sorted(groups, key=lambda x: -x["confidence"])[:48]


def observe(image, objects=None):
    """Extract geometry without any task input. Candidate boxes are optional and must have pixel support."""
    _validate(image, 0)
    H, W = image.shape[:2]
    if min(H, W) < 32:
        return dict(surfaces=[], gaps=[], groups=[], translations=[])
    scale = min(1, 640 / max(W, H))
    im = cv.resize(image, (max(1, round(W * scale)), max(1, round(H * scale))), interpolation=cv.INTER_LINEAR)
    h, w = im.shape[:2]
    if min(h, w) < 32:
        return dict(surfaces=[], gaps=[], groups=[], translations=[])

    def restored(box):
        x, y, r, b = box
        return [round(x * W / w), round(y * H / h), round(r * W / w), round(b * H / h)]

    surfaces = _surfaces(im)
    groups = _small(im, objects or [], scale)
    for i, row in enumerate(surfaces + groups, 1):
        row.update(id=i, box=restored(row["box"]))
        x, y, r, b = row["box"]
        if "members" in row:
            row.update(center=[(x + r - 1) // 2, (y + b - 1) // 2], members=[restored(box) for box in row["members"]])
            row["member_sizes"] = [[u - l, v - t] for l, t, u, v in row["members"]]
        else:
            row["edge"] = [[x, y], [r - 1, y]]
            row["markers"] = _markers(image, row["box"])
    gaps = _gaps(surfaces)
    for gap in gaps:
        gap["ridge_span"] = _ridge(image, gap)
    return dict(surfaces=surfaces, gaps=gaps, groups=groups, translations=[])


def _samples(image, rows):
    if not rows:
        return None
    boxes = np.asarray([obj["box"] for obj in rows], dtype=np.float32)
    patches = []
    for obj in rows:
        x, y, r, b = obj["box"]
        patch = cv.resize(image[y:b, x:r], (16, 8), interpolation=cv.INTER_LINEAR)
        patches.append(patch.ravel())
    return (boxes[:, :2] + boxes[:, 2:]) * 0.5, boxes[:, 2:] - boxes[:, :2], np.asarray(patches, np.float32) / 255


def _displacements(old, new, rows, size):
    """Reciprocal, unambiguous appearance matches. They do not establish identities."""
    if old is None or new is None:
        return
    a, extent, prev = old
    b, shape, curr = new
    difference = (
        (curr * curr).sum(1)[:, None] + (prev * prev).sum(1) - 2 * cv.gemm(curr, prev, 1, None, 0, flags=cv.GEMM_2_T)
    )
    err = np.sqrt(np.maximum(difference, 0) / curr.shape[1])
    aspect = np.abs(np.log(shape[:, None] / extent)).max(axis=2)
    movement = b[:, None] - a
    distance = np.linalg.norm(movement, axis=2) / size
    cost = err + 0.25 * aspect + 0.45 * distance
    cost[(err > 0.20) | (aspect > 0.32) | (distance > 0.25)] = np.inf
    backward = cost.argmin(axis=0)
    for i, j in enumerate(cost.argmin(axis=1)):
        best = cost[i, j]
        if not np.isfinite(best) or backward[j] != i:
            continue
        if (cost[i] < best + 0.018).sum() > 1 or (cost[:, j] < best + 0.018).sum() > 1:
            continue
        rows[i]["shift"] = movement[i, j].tolist()


def _translations(rows, tolerance):
    """Find common shifts of distinct regions. One feature cannot vote for itself twice."""
    active = [o for o in rows if o.get("shift") is not None]
    if len(active) < 2:
        return []
    shifts = np.asarray([o["shift"] for o in active])
    distances = np.linalg.norm(shifts[:, None] - shifts, axis=2)
    same = distances <= tolerance
    used = set()
    groups = []
    for i in np.argsort(-same.sum(axis=1), kind="stable"):
        if i in used:
            continue
        ids = []
        for k in np.flatnonzero(same[i]).tolist():
            if k in used:
                continue
            x, y, r, b = active[k]["box"]
            if any(
                max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
                > 0.5 * min((u - l) * (v - t), (r - x) * (b - y))
                for l, t, u, v in (active[j]["box"] for j in ids)
            ):
                continue
            ids.append(k)
        if len(ids) < 2:
            continue
        used.update(ids)
        delta = shifts[ids].mean(axis=0)
        quality = np.mean([active[k]["confidence"] for k in ids])
        consensus = 1 - distances[i, ids].mean() / tolerance
        groups.append(
            dict(
                delta=np.round(delta, 2).tolist(),
                support=len(ids),
                refs=[active[k]["id"] for k in ids],
                confidence=round(float(quality * consensus), 3),
            )
        )
    return groups


class SurfaceStream:
    """One visual source. Coordinates and shifts are in pixels, time in monotonic ms."""

    def __init__(self, *, max_gap_ms=250):
        if not isfinite(max_gap_ms) or max_gap_ms <= 0:
            raise ValueError("expected a positive gap")
        self.max_gap_ms = max_gap_ms
        self._last = None
        self._samples = {}

    def feed(self, image, ms, *, seq=None, epoch=0, objects=None):
        _validate(image, ms)
        if type(epoch) is not int or epoch < 0:
            raise ValueError("expected a nonnegative epoch")
        if seq is None:
            seq = 0 if self._last is None else self._last[0] + 1
        if type(seq) is not int or seq < 0:
            raise ValueError("expected a nonnegative sequence")
        gap = "initial"
        if self._last is not None:
            old_seq, old_epoch, old_ms, shape = self._last
            if epoch < old_epoch or (epoch == old_epoch and (ms <= old_ms or seq <= old_seq)):
                raise ValueError("non-increasing frame order")
            if epoch != old_epoch:
                gap = "epoch"
            elif shape != image.shape:
                gap = "resize"
            elif seq != old_seq + 1:
                gap = "missing_frame"
            elif ms - old_ms > self.max_gap_ms:
                gap = "time_gap"
            else:
                gap = None
        data = observe(image, objects)
        samples = {}
        scale = max(image.shape[:2])
        for name in ("surfaces", "groups"):
            samples[name] = _samples(image, data[name])
            if not gap:
                _displacements(self._samples[name], samples[name], data[name], scale)
        data.update(
            seq=seq,
            ms=ms,
            epoch=epoch,
            reset=gap,
            translations=_translations(data["surfaces"] + data["groups"], max(2, scale * 0.005)),
        )
        self._samples = samples
        self._last = (seq, epoch, ms, image.shape)
        return data
