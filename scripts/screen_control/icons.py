"""Read-only icon hints use the same weights and preprocessing as the observer."""

from functools import lru_cache

from observer.samples import NAMES
from observer.vision import Model


@lru_cache(maxsize=1)
def network():
    return Model()


def hint(frame, point):
    frame.screen(point)
    x, y = point
    w, h = frame.image.size
    patch = frame.image.crop((max(0, x - 16), max(0, y - 16), min(w, x + 16), min(h, y + 16)))
    if max(b - a for a, b in patch.getextrema()) < 20:
        return "无法区分"
    label, score, _ = network().predict(patch)
    if not score >= 0.90 or label == "other":
        return "无法区分"
    return NAMES[label]
