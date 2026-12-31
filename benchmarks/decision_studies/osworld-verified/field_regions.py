"""Offer an alternative region to the planner only on controlled pages with an unchanged view."""

import cv2
import numpy as np

from visible_policy import Visible


def adjacent(image, label):
    a, b, _, d = label
    gray = cv2.cvtColor(np.asarray(image), cv2.COLOR_RGB2GRAY)
    contrast = cv2.morphologyEx(gray, cv2.MORPH_GRADIENT, np.ones((3, 3), np.uint8))
    edges = (contrast >= 24).astype(np.uint8)
    contours, _ = cv2.findContours(edges, cv2.RETR_LIST, cv2.CHAIN_APPROX_SIMPLE)
    boxes = []
    for contour in contours:
        x, y, w, h = cv2.boundingRect(contour)
        if not (
            20 <= h <= 100 and 3 * h <= w <= 24 * h and abs(a - x) <= max(14, d - b) and -6 <= y - d <= max(15, d - b)
        ):
            continue
        if cv2.contourArea(contour) < 0.85 * w * h or len(cv2.approxPolyDP(contour, 3, True)) != 4:
            continue
        interior = gray[y + 5 : y + h - 5, x + 5 : x + w - 5]
        if np.ptp(interior) > 12:
            continue
        candidate = [x, y, x + w, y + h]
        if not any(max(abs(u - v) for u, v in zip(box, candidate, strict=True)) <= 5 for box in boxes):
            boxes.append(candidate)
    return boxes[0] if len(boxes) == 1 else None


class FieldTrial(Visible):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.offered = self.selected = False

    def _controls(self, view, image):
        rows = super()._controls(view, image)
        if self.offered or not self.descriptions or view["focus"]:
            return rows
        last = self.descriptions[-1].get("label")
        if not last or self.trace.events[-1]["next_view"]["changed"]:
            return rows
        match = [(k, v) for k, v in rows.items() if v["text"] == last]
        if len(match) != 1:
            return rows
        key, row = match[0]
        box = adjacent(image, row["box"])
        if box is None:
            return rows
        self.offered = True
        del rows[key]
        description = "Possible empty input box BELOW label. Prior click on label had no visible effect. Click this ID to focus only if relevant."
        return {"f1": dict(row, box=box, candidate=description), **rows}

    def _resolve(self, item, rows, view, image):
        if item.get("target") == "f1":
            self.selected = True
        return super()._resolve(item, rows, view, image)
