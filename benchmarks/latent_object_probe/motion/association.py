"""Candidate-conditioned assignment and an ordered synthetic event decoder."""

from itertools import permutations
import cv2 as cv
import numpy as np


def unit(x):
    return x / np.maximum(1e-8, np.linalg.norm(x, axis=-1, keepdims=True))


def templates(frame):
    crops = [
        cv.resize(cv.getRectSubPix(frame.image, frame.wh, tuple(p)), (24, 24), interpolation=cv.INTER_AREA)
        for p in frame.xy
    ]
    return unit(np.asarray(crops, np.float32).reshape(len(crops), 24 * 24 * 3) - 127.5)


def grid_rgb(frame):
    im = cv.resize(frame.image, (192, 96), interpolation=cv.INTER_AREA)
    return im.reshape(6, 16, 12, 16, 3).transpose(0, 2, 1, 3, 4).reshape(6, 12, -1).astype(np.float32) - 127.5


def aligned(frame, z):
    # Bilinear ROI average of nine samples on the full-image feature grid.
    h, w, d = z.shape
    corners = np.array(frame.image.shape[1::-1])
    coords = frame.xy[:, None, :] + np.arange(-1, 2)[None, :, None] * np.array(frame.wh) / 3
    x, y = (coords * [w, h] / corners - 0.5).transpose(2, 0, 1)
    wx = np.maximum(0, 1 - abs(x.clip(0, w - 1)[:, :, None] - np.arange(w))).mean(1)
    wy = np.maximum(0, 1 - abs(y.clip(0, h - 1)[:, :, None] - np.arange(h))).mean(1)
    weight = (wy[:, :, None] * wx[:, None, :]).reshape(len(x), h * w)
    return unit(weight.astype(np.float32) @ z.reshape(-1, d))


def distance(p, q, wh):
    return np.linalg.norm((p[:, None] - q[None]) / np.array(wh), axis=2)


def solve(cost):
    """Exhaustive optimal one-to-one assignments for <=3 candidates. Ties are uncertain."""
    n = len(cost)
    if not 1 <= n <= 3 or cost.shape != (n, n) or not np.isfinite(cost).all():
        raise ValueError("expected a finite 1-3 candidate square cost")
    choices = sorted((float(cost[np.arange(n), p].sum()), p) for p in permutations(range(n)))
    if n > 1 and choices[1][0] - choices[0][0] <= 1e-6:
        return None
    return np.array(choices[0][1])


def advance(a, b):
    """Point tracks with forward-backward check, fall back to last location on rejection."""
    old, new = [cv.cvtColor(f.image, cv.COLOR_BGR2GRAY) for f in (a, b)]
    grid = np.stack(np.meshgrid([-0.22, 0, 0.22], [-0.22, 0, 0.22]), axis=-1).reshape(9, 2)
    pts = (a.xy[:, None] + grid * np.array(a.wh)).astype(np.float32).reshape(-1, 2)
    now, ok, _ = cv.calcOpticalFlowPyrLK(old, new, pts, None, winSize=(17, 17), maxLevel=3)
    back, rev, _ = cv.calcOpticalFlowPyrLK(new, old, now, None, winSize=(17, 17), maxLevel=3)
    valid = (ok[:, 0] > 0) & (rev[:, 0] > 0) & (np.linalg.norm(back - pts, axis=1) <= 2)
    shifts = []
    for d, mask in zip((now - pts).reshape(-1, 9, 2), valid.reshape(-1, 9), strict=True):
        shifts.append(np.median(d[mask], axis=0) if mask.sum() >= 3 else [0, 0])
    return a.xy + np.asarray(shifts)


def associate(old, a, b, feats_a, feats_b):
    if b.ms <= a.ms or b.seq <= a.seq or (old and (old.ms >= a.ms or old.seq >= a.seq)):
        raise ValueError("non-increasing time or sequence")
    if not len(a.xy) or len(a.xy) != len(b.xy):
        raise ValueError("do not force assignments across count changes")
    pred = a.xy.copy()
    if old and len(old.xy) == len(a.xy):
        parent = solve(distance(a.xy, old.xy, a.wh))
        if parent is not None:
            pred += (a.xy - old.xy[parent]) * (b.ms - a.ms) / (a.ms - old.ms)
    cost = {
        "geometry": distance(a.xy, b.xy, a.wh),
        "velocity": distance(pred, b.xy, a.wh),
        "LK": distance(advance(a, b), b.xy, a.wh),
    }
    sim = {"RGB": templates(a) @ templates(b).T, "RGB_grid": aligned(a, grid_rgb(a)) @ aligned(b, grid_rgb(b)).T}
    for layer, z_a, z_b in zip((1, 4, 8), feats_a, feats_b, strict=True):
        sim[f"L{layer}"] = aligned(a, z_a) @ aligned(b, z_b).T
    cost.update({k: 1 - v for k, v in sim.items()})
    cost["joint"] = cost["velocity"] + cost["L4"]
    # Alternate: calibrate two terms by within-frame cost ranges.
    cost["joint_norm"] = sum(cost[k] / max(float(np.ptp(cost[k])), 1e-6) for k in ("velocity", "L8"))
    return {name: solve(c) for name, c in cost.items()}, sim


def appearance_ambiguous(a):
    # The inner 20x20 omits most background and compares the two printed motifs.
    inner = [cv.getRectSubPix(a.image, (20, 20), tuple(p)).astype(np.float32) for p in a.xy]
    return len(inner) == 2 and np.mean(abs(inner[0] - inner[1])) < 1


def camera(a, b):
    strips = [cv.cvtColor(f.image[:14], cv.COLOR_BGR2GRAY).astype(np.float32) for f in (a, b)]
    (dx, _), confidence = cv.phaseCorrelate(*strips)
    return float(dx) if confidence > 0.5 else 0


def state(frame):
    # This controlled decoder only measures a red/green indicator at a supplied centre.
    return np.array(
        [float(c[1]) - float(c[2]) for c in frame.image[frame.xy[:, 1].astype(int), frame.xy[:, 0].astype(int)]]
    )


def timeline(frames, endpoints):
    """Intervals in observed order. A 0->2 interval does not imply an exact onset."""
    a, mid, b = frames
    if not a.seq < mid.seq < b.seq or not a.ms < mid.ms < b.ms:
        raise ValueError("out-of-order event evidence")
    counts = [len(f.xy) for f in frames]
    veil = [int(np.all(f.image == 128, axis=2).sum()) > 100 for f in frames]
    output = []

    def record(kind, start=0, end=2, **details):
        output.append(dict(kind=kind, start=frames[start].seq, end=frames[end].seq, **details))

    for i in range(2):
        if veil[i + 1] != veil[i]:
            record("occluded" if veil[i + 1] else "revealed", i, i + 1)
    if counts[0] != counts[2] and not veil[2]:
        record("appeared" if counts[2] > counts[0] else "disappeared", 1 if counts[1] == counts[0] else 0)
    elif counts[0] == counts[2] != counts[1] and not any(veil):
        record("transient", middle=mid.seq)
    permutation = endpoints
    if counts[1] == 0 and appearance_ambiguous(a):
        permutation = None
    if counts[0] == counts[2] and counts[0] == 2:
        if permutation is None:
            record("uncertain")
        else:
            q = b.xy[permutation]
            if (a.xy[1, 0] - a.xy[0, 0]) * (q[1, 0] - q[0, 0]) < 0:
                record("relation", first_object="left_to_right")
            shift = camera(a, b)
            if np.max(np.linalg.norm(q - a.xy - [shift, 0], axis=1)) > 5:
                record("moved", screen_delta=(q - a.xy).tolist(), camera_dx=round(shift, 3))
            before, after = state(a), state(b)[permutation]
            if (before * after < 0).any():
                record("state", before=before.tolist(), after=after.tolist())
    return output


def events(frames, endpoints):
    return {record["kind"] for record in timeline(frames, endpoints)}
