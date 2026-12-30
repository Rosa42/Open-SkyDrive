"""Additional frame-local outline observations for a visual callout.

Background strokes can join a control to another contour. A fitted arc is
only a proposal. Its entire boundary must have distributed raw edge support.
No generated pixels, prior crop, target vocabulary, or state from another frame.
"""

import cv2 as cv
import numpy as np

from freefall.perception import visual_clauses as vc
from freefall.perception.controls import _iou


_ANGLES = np.arange(72) * (2 * np.pi / 72)
_DIRECTIONS = np.stack([np.cos(_ANGLES), np.sin(_ANGLES)])


def _arc(contour, shape, origin, pointer, side, unit):
    (cx, cy), (w, h), angle = cv.fitEllipse(contour)
    if (
        not np.isfinite((cx, cy, w, h, angle)).all()
        or min(w, h) < max(10, 0.65 * max(w, h))
        or max(w, h) > 2.3 * unit
        or not 1.6 * max(w, h) <= len(contour) <= 6 * max(w, h)
    ):
        return None
    radians = np.deg2rad(angle)
    co, si = np.cos(radians), np.sin(radians)
    rot = np.array([[co, -si], [si, co]])
    radii = np.array([[w], [h]]) / 2
    offsets = np.array([[cx], [cy]])
    xx, yy = rot @ (_DIRECTIONS * radii) + offsets
    l, t, r, b = [round(float(v)) for v in (xx.min(), yy.min(), xx.max(), yy.max())]
    if min(l, t) <= 1 or r >= shape[1] - 2 or b >= shape[0] - 2:
        return None
    x, y = origin
    box = x + l, y + t, x + r, y + b
    if not vc._subjects(pointer, side, [box], unit):
        return None
    # A bounding ellipse through unrelated short strokes is insufficient.
    # The original connected edge must itself largely follow the fit.
    coords = rot.T @ (contour[:, 0, :].T - offsets) / radii
    error = np.abs(np.hypot(*coords) - 1)
    if (error <= 0.06).mean() < 0.85:
        return None
    return box, np.rint(xx).astype(int), np.rint(yy).astype(int)


def _evidence(plane, origin, pointer, side, unit):
    edges = cv.Canny(cv.GaussianBlur(plane, (5, 5), 1), 20, 55)
    paths = cv.findContours(edges, cv.RETR_LIST, cv.CHAIN_APPROX_NONE)[0]
    distance = None
    allowed = []
    examined = 0
    for contour in paths:
        if len(contour) < max(16, unit * 0.35):
            continue
        x, y, w, h = cv.boundingRect(contour)
        if max(w, h) < unit * 0.22 or min(w, h) < 5:
            continue
        # Discard edges entirely behind the pointer before spending a fit.
        # The allowed box can overlap the tip by at most 0.15 of its span.
        # Even the largest admissible ellipse plus the residual band
        # cannot reach half a pane height in the opposite direction.
        axis = 1 if side < 2 else 0
        low = origin[axis] + (x, y)[axis]
        high = low + (w, h)[axis]
        if side % 2 == 0 and high < pointer[axis + 2] - unit / 2:
            continue
        if side % 2 and low > pointer[axis] + unit / 2:
            continue
        examined += 1
        if examined > 64:
            return None
        result = _arc(contour, edges.shape, origin, pointer, side, unit)
        if result is None:
            continue
        box, xx, yy = result
        if distance is None:
            distance = cv.distanceTransform(cv.bitwise_not(edges), cv.DIST_L2, 3)
        span = min(box[2] - box[0], box[3] - box[1])
        supported = distance[yy, xx] <= min(2.0, max(1.0, span * 0.02))
        sectors = supported.reshape(8, -1).sum(axis=1)
        if supported.mean() >= 0.90 and sectors.min() >= 5:
            allowed.append(box)
    if not allowed:
        return ()
    # A nested outline is a competing measurement, even at a shared center.
    if np.ptp(allowed, axis=0).max() > 1:
        return None
    return (tuple(round(float(v)) for v in np.median(allowed, axis=0)),)


def pair(view, origin, pointer, side, unit):
    """Require independent fits. All agreeing projections remain subject to later appearance checks."""
    evidence = []
    layers = []
    for layer in (*cv.split(view), cv.cvtColor(view, cv.COLOR_BGR2GRAY)):
        if any(np.array_equal(layer, other) for other in layers):
            continue
        layers.append(layer)
        found = _evidence(layer, origin, pointer, side, unit)
        if found is None:
            return None
        evidence.extend(found)
    if len(evidence) < 2 or np.ptp(evidence, axis=0).max() > 1:
        return None
    if any(_iou(a, b) < 0.90 for a in evidence for b in evidence):
        return None
    return tuple(evidence)
