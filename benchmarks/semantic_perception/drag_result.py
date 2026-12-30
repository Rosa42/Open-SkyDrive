"""Read back a large completed drag when the original geometric track has ended."""

import cv2 as cv
import numpy as np


def _sample(image, region):
    x, y, r, b = region
    if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]) or min(r - x, b - y) < 12:
        return None
    return cv.resize(image[y:b, x:r], (48, 48), interpolation=cv.INTER_AREA)


class DragProof:
    """One motion, one active request. Never generate coordinates from an old patch."""

    def __init__(self, image, state, binding, destination):
        self.stamp = (state["stream"], state["epoch"], state["seq"], state["ms"])
        self.binding = binding.copy()
        self.end = tuple(destination)
        self.patch = _sample(image, binding["region"])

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
        mask = np.max(cv.morphologyEx(self.patch, cv.MORPH_GRADIENT, None), axis=2) > 30
        if mask.mean() < 0.035:
            return False

        def agreement(patch):
            error = np.max(cv.absdiff(patch, self.patch), axis=2)
            return float((error[mask] < 32).mean())

        return agreement(dst) >= 0.75 and agreement(src) < 0.35
