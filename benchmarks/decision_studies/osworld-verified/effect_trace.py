"""Report adjacent observations, never infer application success from pixel changes."""

from collections import deque
from copy import deepcopy
from hashlib import sha256

from PIL import ImageChops


def changed(image):
    return image.width * image.height - image.histogram()[0]


def difference(before, after, choice, *, lite=False):
    r, g, b = ImageChops.difference(before, after).split()
    mask = ImageChops.lighter(r, ImageChops.lighter(g, b))
    result = dict(changed=changed(mask))
    if choice["action"] in ("left_click", "right_click", "double_click"):
        # A neighbourhood around the proposed point, not the observed OS cursor.
        def project(n, size):
            if lite:
                return max(0, min(size - 1, round(n / 1000.0 * size)))
            return n * size // 1000

        x, y = [project(n, size) for n, size in zip(choice["coordinate"], mask.size, strict=True)]
        near = mask.crop((max(0, x-48), max(0, y-48), min(mask.width, x+49), min(mask.height, y+49)))
        result.update(near_click=changed(near), area=near.width * near.height)
    return result


class Trace:
    """Only validated model-format actions. Export events, never the in-memory state."""

    def __init__(self, *, lite=False):
        self._lite = lite
        self._frames = deque(maxlen=4)
        self.events = []
        self._image = None
        self._selected = None

    def observe(self, pixels, history):
        linked = bool(history) and self._selected is not None and history[-1] == self._selected
        if not linked:
            self._frames.clear()
        self._frames.append((pixels.size, sha256(pixels.tobytes()).digest()))
        if not history:
            self.events = []
        elif linked:
            stats = difference(self._image, pixels, self._selected, lite=self._lite)
            if len(self._frames) == 4:
                a, b, c, d = self._frames
                if a == c and b == d and a != b:
                    stats["alternating_frames"] = True
            self.events[-1]["next_view"] = stats
        self._image = pixels
        self._selected = None

    def choose(self, proposed, selected):
        self.events.append(dict(
            proposed=proposed["action"], selected=selected["action"],
            source="model" if proposed == selected else "repeat_guard", next_view=None,
        ))
        self._selected = deepcopy(selected)
