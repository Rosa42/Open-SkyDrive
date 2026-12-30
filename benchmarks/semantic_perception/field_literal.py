"""Receipt-only proof for one unrelated row whose original capitalization differs.

Keep the actual spelling, never a guessed replacement. Both post-write reads
must reproduce every literal value except the new target and a *different*
row's unchanged, now untranscribed, redundant index.
"""

from dataclasses import dataclass, field

import numpy as np

if __package__:
    from .field_readback import _layout
    from .field_unchanged import _current, _prior
else:
    from field_readback import _layout
    from field_unchanged import _current, _prior


@dataclass
class Literal:
    row: int
    target: tuple
    layout: tuple
    original: dict
    box: tuple
    patch: np.ndarray
    times: dict = field(default_factory=dict)

    @classmethod
    def prepare(cls, state, grid, image, row, title, target, stamp):
        layout = _layout(grid)
        if not layout or not _current(state):
            return None
        prior = _prior(state, grid)
        if not prior or prior[0] != stamp or any(not v[0] and v[1] for v in prior[1].values()):
            return None
        address = target["row"], target["col"]
        if row == address[0] or prior[1].get(address) != ("", False, False, True):
            return None
        x, y, r, b = title["box"]
        if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]):
            return None
        crop = image[y:b, x:r]
        if np.max(np.ptp(crop, axis=(0, 1))) <= 12:
            return None
        return cls(row, address, layout, prior[1], tuple(title["box"]), crop.copy())

    def same(self, state, image):
        x, y, r, b = self.box
        if (
            state["seq"] in self.times
            or len(self.times) >= 32
            or not _current(state)
            or not np.array_equal(self.patch, image[y:b, x:r])
        ):
            return False
        self.times[state["seq"]] = state["ms"]
        return True

    def matches(self, state, grid, row, target, stamp, reading):
        if (
            row in (self.row, self.target[0])
            or self.target != (target["row"], target["col"])
            or not stamp
            or self.times.get(stamp[0]) != stamp[1]
            or not _current(state)
            or _layout(grid) != self.layout
            or not target["text"].isascii()
            or not target["text"].isdecimal()
        ):
            return False
        publication = _prior(state, grid)
        if not publication or publication[0] != stamp:
            return False
        cells = publication[1]
        cols, rows = self.layout[3:]
        omitted = (row, cols[0])
        if (
            cells.get(omitted) != ("", True, True, False)
            or cells.get(self.target) != (target["text"], True, False, False)
            or cells.keys() != self.original.keys()
            or any(cells[k] != v for k, v in self.original.items() if k not in (omitted, self.target))
        ):
            return False
        # Independent names and number must be tightly located, same batch.
        required = {(self.row, c) for c in cols} | {(self.target[0], cols[-1]), (rows[-1], self.target[1])}
        evidence = [c for c in grid["cells"] if (c["row"], c["col"]) in required]
        return len(evidence) == len(required) and all(reading(state, c) == stamp for c in evidence)
