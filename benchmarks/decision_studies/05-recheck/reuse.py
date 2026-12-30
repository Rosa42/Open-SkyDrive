"""Prove a lossless translation on one static flat text card. No coordinates escape."""

import cv2
import numpy as np


def parts(img):
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    # This is only a proposal. Compare every original BGR pixel below.
    _, mask = cv2.threshold(gray, 0, 255, cv2.THRESH_BINARY_INV | cv2.THRESH_OTSU)
    x, y, w, h = cv2.boundingRect(mask)
    if not w or x < 3 or y < 3 or x + w + 3 > img.shape[1] or y + h + 3 > img.shape[0]:
        return None
    ys, xs = slice(y - 3, y + h + 3), slice(x - 3, x + w + 3)
    patch = img[ys, xs]
    bg = patch[0, 0]
    if not all(np.all(edge == bg) for edge in (patch[0], patch[-1], patch[:, 0], patch[:, -1])):
        return None
    blank = img.copy()
    blank[ys, xs] = bg
    return patch, blank


def same_text(first, second):
    if (
        first.shape != second.shape
        or first.dtype != np.uint8
        or second.dtype != np.uint8
        or first.ndim != 3
        or first.shape[2] != 3
        or first.size == 0
    ):
        return False
    if np.array_equal(first, second):
        return True
    a, b = parts(first), parts(second)
    return bool(a and b and np.array_equal(a[0], b[0]) and np.array_equal(a[1], b[1]))
