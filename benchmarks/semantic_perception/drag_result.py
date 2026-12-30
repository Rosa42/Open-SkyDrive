"""Read back a large completed drag when the original geometric track has ended."""

import cv2 as cv
import numpy as np


def _sample(image, region):
    x, y, r, b = region
    if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]) or min(r - x, b - y) < 12:
        return None
    return cv.resize(image[y:b, x:r], (48, 48), interpolation=cv.INTER_AREA)


def _edges(patch):
    return np.max(cv.morphologyEx(patch, cv.MORPH_GRADIENT, None), axis=2) > 30


def _coverage(edges, other):
    return float(cv.dilate(other.astype(np.uint8), None)[edges].mean()) if edges.any() else 0.0


class DragProof:
    """One motion, one active request. Never generate coordinates from an old patch."""

    def __init__(self, image, state, binding, destination):
        self.stamp = (state["stream"], state["epoch"], state["seq"], state["ms"])
        self.binding = binding.copy()
        self.end = tuple(destination)
        self.patch = _sample(image, binding["region"])
        x, y, r, b = binding["region"]
        u, v = self.end[0] - (r - x) // 2, self.end[1] - (b - y) // 2
        self.prior = _sample(image, (u, v, u + r - x, v + b - y))

    def reacquired(self, image, state, new):
        stream, epoch, seq, ms = self.stamp
        old = self.binding
        if (
            image is None
            or self.patch is None
            or (state["stream"], state["epoch"]) != (stream, epoch)
            or state.get("reset")
            or not 0 < state["ms"] - ms <= 3200
            or old["box"] != new["box"]
            or not old.get("inspector")
            or new.get("inspector") != old["inspector"]
            or any(o.get("id") == old["id"] for o in state["objects"])
        ):
            return False
        tracks = [o for o in state["objects"] if o.get("id") == new["id"]]
        if (
            len(tracks) != 1
            or tracks[0].get("status") != "tracked"
            or not seq < tracks[0].get("since", -1) <= state["seq"]
        ):
            return False
        a, b = old["region"], new["region"]
        for i in (0, 1):
            size = a[i + 2] - a[i]
            if abs(size - (b[i + 2] - b[i])) > max(2, 0.10 * size) or abs((b[i + 2] + b[i]) / 2 - self.end[i]) > max(
                3, 0.12 * size
            ):
                return False
        src, dst = _sample(image, a), _sample(image, b)
        if src is None or dst is None:
            return False
        # Preserve the high-contrast part of the object even against a
        # changing canvas. A plain uniform patch cannot establish identity.
        mask = _edges(self.patch)
        if mask.mean() < 0.035:
            return False

        def agreement(patch):
            error = np.max(cv.absdiff(patch, self.patch), axis=2)
            return float((error[mask] < 32).mean())

        if self.prior is None or agreement(dst) < 0.75:
            return False
        gone, arrived, before = _edges(src), _edges(dst), _edges(self.prior)
        if _coverage(mask, gone) >= 0.6 or _coverage(mask, before) >= 0.6:
            return False
        if agreement(src) < 0.35:
            return True
        # A flat shape's contour straddles the background, which can
        # stay unchanged on both sides of a translation. Require the
        # rest of the patch to move too, with a new contour at the end.
        if mask.mean() > 0.4 or gone.mean() > 0.01 or before.mean() > 0.01:
            return False

        def body(patch):
            error = np.max(cv.absdiff(patch, self.patch), axis=2)
            return float((error[~mask] < 32).mean())

        return (
            body(src) < 0.35
            and body(self.prior) < 0.35
            and body(dst) >= 0.85
            and min(_coverage(mask, arrived), _coverage(arrived, mask)) >= 0.85
        )
