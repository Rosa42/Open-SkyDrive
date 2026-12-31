"""Report adjacent observations, never infer application success from pixel changes."""

from copy import deepcopy

from PIL import ImageChops


def changed(image):
    return image.width * image.height - image.histogram()[0]


def difference(before, after, choice):
    r, g, b = ImageChops.difference(before, after).split()
    mask = ImageChops.lighter(r, ImageChops.lighter(g, b))
    result = dict(changed=changed(mask))
    if choice["action"] in ("left_click", "right_click", "double_click"):
        # A neighbourhood around the proposed point, not the observed OS cursor.
        x, y = [n * size // 1000 for n, size in zip(choice["coordinate"], mask.size, strict=True)]
        near = mask.crop((max(0, x-48), max(0, y-48), min(mask.width, x+49), min(mask.height, y+49)))
        result.update(near_click=changed(near), area=near.width * near.height)
    return result


class Trace:
    """Only validated model-format actions. Export events, never the in-memory state."""

    def __init__(self):
        self.events = []
        self._image = None
        self._selected = None

    def observe(self, pixels, history):
        if not history:
            self.events = []
        elif self._selected is not None and history[-1] == self._selected:
            self.events[-1]["next_view"] = difference(self._image, pixels, self._selected)
        self._image = pixels
        self._selected = None

    def choose(self, proposed, selected):
        self.events.append(dict(
            proposed=proposed["action"], selected=selected["action"],
            source="model" if proposed == selected else "repeat_guard", next_view=None,
        ))
        self._selected = deepcopy(selected)
