"""Receipt-only witness for one previously verified, now unread numeric cell."""

from dataclasses import dataclass

import numpy as np

from .field_readback import _layout, _publication


def _current(state):
    if state["ms"] > state.get("expires_ms", state["ms"]):
        return False
    for obj in state["objects"]:
        if obj.get("text"):
            clock = obj.get("evidence", {}).get("text", {})
            if any(clock[k] != state[k] for k in ("stream", "epoch") if k in clock):
                return False
    return True


def _prior(state, grid):
    """The prior only needs the form. Reject even edge contact with a field or label."""
    cells = grid["cells"]
    used = {uid for cell in cells for uid in cell["text_ids"]}
    left, top, right, bottom = grid["box"]
    objects = []
    for obj in state["objects"]:
        if obj.get("text") and obj["id"] not in used and obj.get("box"):
            x, y, r, b = obj["box"]
            if x >= right or y >= bottom or r <= left or b <= top:
                objects.append(obj)
                continue
            # A label outside the panel can have detector padding crossing
            # a blank corner. Never exclude a reading inside the panel.
            if not (2 * left <= x + r <= 2 * right and 2 * top <= y + b <= 2 * bottom):
                for cell in cells:
                    l, t, u, v = cell["box"]
                    if (
                        x < u
                        and y < v
                        and r > l
                        and b > t
                        and (
                            cell["row"] not in grid["header_rows"]
                            or cell["col"] not in grid["header_cols"]
                            or cell["ink"]
                            or cell["text"]
                        )
                    ):
                        return None
                continue
        objects.append(obj)
    return _publication(dict(state, objects=objects), grid)


def _address(state, cells, layout, fields, key, stamp, reading):
    cell = fields[key]
    i, j = cell["row"], cell["col"]
    _, _, _, cols, rows = layout
    row, column = cells.get((i, cols[-1])), cells.get((rows[-1], j))
    if (
        not row
        or not column
        or cell != cells.get((i, j))
        or cell["header"]
        or i in rows
        or j in cols
        or not row["header"]
        or not column["header"]
        or (row["text"], column["text"]) != key
        or not all(cell["row_labels"])
        or not all(cell["column_labels"])
        or [cells.get((i, k), {}).get("text") for k in cols] != list(cell["row_labels"])
        or [cells.get((k, j), {}).get("text") for k in rows] != list(cell["column_labels"])
        or reading(state, row) != stamp
        or reading(state, column) != stamp
    ):
        return None
    return i, j


@dataclass
class Unchanged:
    """Use the existing whole-panel post-write continuity check, never fill fields."""

    layout: tuple
    prior: dict
    patches: dict
    target: tuple
    first: tuple | None = None

    @classmethod
    def prepare(cls, state, grid, image, fields, key, verified, reading):
        layout = _layout(grid)
        if (
            not layout
            or not _current(state)
            or image is None
            or image.dtype != np.uint8
            or image.shape != (state["height"], state["width"], 3)
        ):
            return None
        publication = _prior(state, grid)
        if not publication:
            return None
        stamp, prior = publication
        if any(not text and ink for text, ink, _, _ in prior.values()):
            return None
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        target = _address(state, cells, layout, fields, key, stamp, reading)
        if not target or prior[target] != ("", False, False, True):
            return None
        patches = {}
        for address, token in verified.items():
            if (
                address not in fields
                or address == key
                or len(token) != 5
                or token[1:3] != address
                or token[0] not in ("copy", "assign", "adjust")
            ):
                continue
            cell = fields[address]
            text = cell["text"]
            if (
                cell["entry"]
                or not text.isascii()
                or not text.isdecimal()
                or text != token[3]
                or reading(state, cell) != stamp
                or not _address(state, cells, layout, fields, address, stamp, reading)
            ):
                continue
            x, y, r, b = cell["box"]
            if 0 <= x < r <= state["width"] and 0 <= y < b <= state["height"]:
                patch = image[y:b, x:r]
                if np.max(np.ptp(patch, axis=(0, 1))) > 12:
                    patches[address] = patch.copy()
        return cls(layout, prior, patches, target) if patches else None

    def observe(self, state, grid, image, fields, proof, signature, values, reading):
        # Called only after SameTable.advance verified every post-write
        # frame, including those before the first OCR publication arrived.
        if not _current(state):
            return None
        if not fields and self.first is None and not any(obj.get("text") for obj in state["objects"]):
            return "wait"
        if signature != proof.signature or _layout(grid) != self.layout:
            return None
        changes = [k for k in values if values[k] != proof.expected[k]]
        if len(changes) != 1 or changes[0] not in self.patches or values[changes[0]] != ("", False):
            return None
        missing = changes[0]
        publication = _publication(state, grid)
        if not publication:
            return None
        stamp, current = publication
        if proof.table.times.get(stamp[0]) != stamp[1]:
            return None
        cells = {(c["row"], c["col"]): c for c in grid["cells"]}
        target = proof.token[1:3]
        old = _address(state, cells, self.layout, fields, missing, stamp, reading)
        if (
            not old
            or _address(state, cells, self.layout, fields, target, stamp, reading) != self.target
            or reading(state, fields[target]) != stamp
            or current[self.target] != (proof.expected[target][0], True, False, False)
            or current[old] != ("", True, False, False)
            or any(current[k] != value for k, value in self.prior.items() if k not in (old, self.target))
        ):
            return None
        x, y, r, b = fields[missing]["box"]
        if not np.array_equal(self.patches[missing], image[y:b, x:r]):
            return None
        if self.first is None:
            self.first = missing, stamp
        address, first = self.first
        if address != missing or stamp < first:
            return None
        if stamp == first:
            return "wait"
        if stamp[0] <= first[0] or stamp[1] <= first[1]:
            return None
        proof.first = first[0]  # for the completed receipt only
        return "verified"
