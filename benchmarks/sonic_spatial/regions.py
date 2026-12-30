"""Category-free proposals. No templates, scene metadata, text, or coordinates as input."""

import cv2 as cv
import numpy as np


def pair_iou(a, b):
    a = np.asarray(a, float).reshape(-1, 1, 4)
    b = np.asarray(b, float).reshape(1, -1, 4)
    inter = np.maximum(0, np.minimum(a[..., 2:], b[..., 2:]) - np.maximum(a[..., :2], b[..., :2])).prod(-1)

    def area(z):
        return (z[..., 2:] - z[..., :2]).prod(-1)

    return inter / np.maximum(1, area(a) + area(b) - inter)


def rank(rows, limit=32):
    rows = sorted(rows, key=lambda row: -row["score"])
    if not rows:
        return []
    rects = np.array([r["box"] for r in rows])
    # Linear work per retained region, without a pairwise proposal matrix.
    keep = []
    skipped = np.zeros(len(rows), bool)
    for i, row in enumerate(rows):
        if skipped[i]:
            continue
        keep.append(row)
        if len(keep) >= limit:
            break
        skipped |= pair_iou(rects[i], rects)[0] > 0.66
    return keep


def pixels(bgr, limit=32):
    """Color edges at three closing radii. Preserve inner and outer contours."""
    h, w = bgr.shape[:2]
    s = min(1.0, 640 / w)
    im = cv.resize(bgr, None, fx=s, fy=s, interpolation=cv.INTER_AREA) if s < 1 else bgr
    H, W = im.shape[:2]
    soft = cv.GaussianBlur(im, (3, 3), 0.65)
    edge = cv.Canny(soft, 29, 78, L2gradient=True)
    rows = []
    for k in (3, 9, 19):
        closed = cv.morphologyEx(edge, cv.MORPH_CLOSE, cv.getStructuringElement(cv.MORPH_ELLIPSE, (k, k)))
        for contour in cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(contour)
            area = a * b
            if min(a, b) < max(3, W * 0.012) or not 0.00065 * H * W <= area <= 0.4 * H * W or max(a / b, b / a) > 12:
                continue
            fill = cv.contourArea(contour) / area
            if fill < 0.16:
                continue
            # Larger, compact, isolated contours receive higher priority.
            score = (area / (H * W)) ** 0.22 * (0.35 + fill) / (1 + 0.012 * k)
            xy = np.rint([x * w / W, y * h / H, (x + a) * w / W, (y + b) * h / H]).astype(int)
            poly = cv.approxPolyDP(contour, max(1, cv.arcLength(contour, True) * 0.012), True)[:, 0]
            poly = np.rint(poly * [w / W, h / H]).astype(int)
            rows.append(dict(box=xy.tolist(), score=round(float(score), 5), method="edge", polygon=poly.tolist()))
    return rank(rows, limit)


def graph(feature, transform, shape, limit=32):
    """Connected cuts of a 4-neighbour token graph. Store the actual token masks."""
    h, w = feature.shape[:2]
    z = feature.reshape(h * w, -1)
    z = z - z.mean(0)
    z = z / np.maximum(1e-9, np.linalg.norm(z, axis=1, keepdims=True))
    ids = np.arange(h * w).reshape(h, w)
    a = np.r_[ids[:, :-1].ravel(), ids[:-1].ravel()]
    b = np.r_[ids[:, 1:].ravel(), ids[1:].ravel()]
    dist = 1 - np.einsum("ij,ij->i", z[a], z[b])
    sx, sy, px, py = transform
    H, W = shape[:2]
    rows = []
    for q in (25, 45, 65, 80):
        # Insert one bridge cell per edge. Diagonals are never neighbours.
        grid = np.zeros((h * 2 - 1, w * 2 - 1), np.uint8)
        grid[::2, ::2] = 1
        grid[a // w + b // w, a % w + b % w] = dist <= np.percentile(dist, q)
        n, labels = cv.connectedComponents(grid, connectivity=4)
        labs = labels[::2, ::2].ravel()
        boundary = labs[a] != labs[b]
        sides = np.r_[labs[a][boundary], labs[b][boundary]]
        strength = np.bincount(sides, np.tile(dist[boundary], 2), minlength=n) / np.maximum(
            1, np.bincount(sides, minlength=n)
        )
        for j in np.flatnonzero(np.bincount(labs, minlength=n) >= 2):
            if j == 0:
                continue
            tokens = np.flatnonzero(labs == j)
            y, x = np.divmod(tokens, w)
            l, t, r, d = x.min(), y.min(), x.max() + 1, y.max() + 1
            fill = len(x) / ((r - l) * (d - t))
            if fill < 0.32 or (r - l) * (d - t) > 0.42 * w * h:
                continue
            box = np.rint([(l * 16 - px) / sx, (t * 16 - py) / sy, (r * 16 - px) / sx, (d * 16 - py) / sy])
            box = np.clip(box, 0, [W, H, W, H]).astype(int).tolist()
            if box[0] >= box[2] or box[1] >= box[3]:
                continue
            score = strength[j] * fill**0.5 * (len(x) / (h * w)) ** 0.22
            rows.append(dict(box=box, score=round(float(score), 5), method="graph", cells=tokens.tolist()))
    return rank(rows, limit)


def combine(edges, cells, limit=32):
    # Interleave by rank, preserving both candidate sources up to NMS.
    order = [g[j] for j in range(max(len(edges), len(cells))) for g in (edges, cells) if j < len(g)]
    boxes = [o["box"] for o in order]
    overlap = pair_iou(boxes, boxes) > 0.66
    skip = np.zeros(len(order), bool)
    result = []
    for j, row in enumerate(order):
        if not skip[j]:
            result.append(row)
            skip |= overlap[j]
            if len(result) == limit:
                break
    return result


def clusters(x, cut=0.80):
    """Deterministic complete linkage above a fixed cosine threshold. IDs local to this frame."""
    sim = x @ x.T
    groups = []
    for i in range(len(x)):
        scores = [sim[i, g].min() for g in groups]
        if scores and max(scores) >= cut:
            groups[int(np.argmax(scores))].append(i)
        else:
            groups.append([i])
    labels = [None] * len(x)
    for j, g in enumerate(groups):
        for i in g:
            labels[i] = j
    return labels


def contrast(bgr, limit=16):
    """Small high-contrast islands including thin shapes and groups, all channel signs."""
    h, w = bgr.shape[:2]
    im = cv.resize(bgr, (480, max(1, round(480 * h / w))), interpolation=cv.INTER_AREA)
    H, W = im.shape[:2]
    delta = cv.subtract(im, cv.blur(im, (25, 25)), dtype=cv.CV_16S)
    lo, mid, hi = cv.split(delta)
    chroma = cv.max(cv.max(lo, hi), mid) - cv.min(cv.min(lo, hi), mid)
    lum = cv.convertScaleAbs(
        cv.cvtColor(im, cv.COLOR_BGR2GRAY).astype(np.int16) - cv.cvtColor(cv.blur(im, (21, 21)), cv.COLOR_BGR2GRAY),
        alpha=0.52,
    )
    d = cv.max(cv.convertScaleAbs(chroma), lum)
    rows = []
    for threshold in [39, 64]:
        mask = (d > threshold).astype(np.uint8)
        closed = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((5, 7), np.uint8))
        for c in cv.findContours(closed, cv.RETR_LIST, cv.CHAIN_APPROX_SIMPLE)[0]:
            x, y, a, b = cv.boundingRect(c)
            if min(a, b) < 5 or not 0.00055 * W * H <= a * b <= 0.06 * W * H or max(a / b, b / a) > 9:
                continue
            local = d[y : y + b, x : x + a]
            score = local.mean() * (a * b) ** 0.16 * (0.5 + cv.contourArea(c) / (a * b))
            box = np.rint([x * w / W, y * h / H, (x + a) * w / W, (y + b) * h / H]).astype(int)
            polygon = cv.approxPolyDP(c, max(1, cv.arcLength(c, True) * 0.01), True)[:, 0]
            rows.append(
                dict(
                    box=box.tolist(),
                    score=round(float(score), 4),
                    method="contrast",
                    polygon=np.rint(polygon * [w / W, h / H]).astype(int).tolist(),
                )
            )
    return rank(rows, limit)


def discover(bgr):
    edges = pixels(bgr)
    # Prioritize well-defined outlines when a high-contrast island overlaps one.
    return combine(edges, contrast(bgr, 12))
