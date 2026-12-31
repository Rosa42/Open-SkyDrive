"""Evidence for one numeric edit on a bounded, visually ruled table.

Only the isolated sheet adapter uses this. An outline is not evidence of OS
keyboard focus, nor a replacement for foreground checks on native windows.
"""

import cv2 as cv
import numpy as np


def _inside(image, box):
    l, t, r, b = box
    if not (0 <= l < r <= image.shape[1] and 0 <= t < b <= image.shape[0] and min(r - l, b - t) >= 16):
        raise ValueError("missing or cropped cell")
    return image[t + 5 : b - 5, l + 5 : r - 5]


def _edge(strip):
    # Look for a continuous, contrasting stroke near the measured grid line.
    # Compare against the cell interior rather than a particular theme colour.
    background = np.median(strip[-3:], axis=(0, 1))
    signal = np.max(np.abs(strip[:8].astype(np.float32) - background), axis=2)
    return bool((signal > 69).mean(axis=1).max() > 0.68)


def _outline(image, box):
    l, t, r, b = box
    return all(
        _edge(s)
        for s in (
            image[t - 4 : t + 11, l + 7 : r - 7],
            image[b - 10 : b + 5, l + 7 : r - 7][::-1],
            image[t + 7 : b - 7, l - 4 : l + 11].transpose(1, 0, 2),
            image[t + 7 : b - 7, r - 10 : r + 5].transpose(1, 0, 2)[::-1],
        )
    )


def _changed(a, b):
    delta = cv.absdiff(cv.cvtColor(a, cv.COLOR_BGR2GRAY), cv.cvtColor(b, cv.COLOR_BGR2GRAY))
    return cv.countNonZero(cv.threshold(delta, 58, 255, cv.THRESH_BINARY)[1]) >= 6


class CellFocus:
    """Bind two text anchors and the pre-edit content across a click and typing."""

    def __init__(self, image, box, anchors):
        self.box = tuple(box)
        self.shape = image.shape
        l, t, r, b = box
        if min(l, t, image.shape[1] - r, image.shape[0] - b) < 5 or min(r - l, b - t) < 24 or len(anchors) < 2:
            raise ValueError("insufficient visible anchors")
        self.anchors = [(tuple(anchor), _inside(image, anchor).copy()) for anchor in anchors]
        if len(set(key for key, _ in self.anchors)) != len(self.anchors) or any(
            not np.ptp(crop) > 55 for _, crop in self.anchors
        ):
            raise ValueError("blank or duplicate anchor")
        self.before = _inside(image, box).copy()
        self.already_selected = _outline(image, box)

    def _same_panel(self, image):
        return image.shape == self.shape and all(
            not _changed(original, _inside(image, rect)) for rect, original in self.anchors
        )

    def visible(self, image):
        return self._same_panel(image) and _outline(image, self.box)

    def after_enter(self, image):
        return (
            self._same_panel(image)
            and not _outline(image, self.box)
            and _changed(self.before, _inside(image, self.box))
        )

    def focused(self, image):
        return not self.already_selected and self.visible(image) and not _changed(self.before, _inside(image, self.box))

    def editing(self, image):
        if not self.visible(image):
            return False
        delta = cv.absdiff(self.before, _inside(image, self.box)).max(axis=2) > 58
        return delta.sum() >= 10 and delta.any(axis=0).sum() >= 4
