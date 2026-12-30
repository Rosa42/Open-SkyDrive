"""Evidence that one intervening OCR batch only omitted non-target row names."""

import numpy as np


def _layout(grid):
    if (
        not grid or grid.get("reason") != "observed" or grid.get("ambiguous")
        or len(grid.get("header_cols", ())) < 2 or len(grid.get("header_rows", ())) < 2
        or not grid.get("x_edges") or not grid.get("y_edges") or not grid.get("box")
    ):
        return None
    return tuple(tuple(grid[k]) for k in ("box", "x_edges", "y_edges", "header_cols", "header_rows"))


def _publication(state, grid):
    """Keep cell locations and readings, never infer missing text from pixels."""
    source = grid.get("source") or {}
    if any(source.get(k) != state.get(k) for k in ("stream", "epoch", "seq", "ms")):
        return None
    batch, cells, used = set(), {}, set()
    visible = {}
    for obj in state["objects"]:
        if obj.get("text"):
            if obj["id"] in visible or not obj.get("box"):
                return None
            visible[obj["id"]] = obj
    xs, ys = grid["x_edges"], grid["y_edges"]
    if list(grid["box"]) != [xs[0], ys[0], xs[-1], ys[-1]]:
        return None
    for cell in grid["cells"]:
        i, j = cell["row"], cell["col"]
        if (
            cell["ambiguous"] or (i, j) in cells
            or not 0 <= i < len(ys) - 1 or not 0 <= j < len(xs) - 1
            or list(cell["box"]) != [xs[j], ys[i], xs[j + 1], ys[i + 1]]
        ):
            return None
        text, ids = cell["text"], cell["text_ids"]
        if len(ids) != int(bool(text)):
            return None
        if text:
            obj = visible.get(ids[0])
            if (
                ids[0] in used or not cell["ink"] or not obj or obj["text"] != text
                or obj.get("status") not in ("observed", "tracked")
            ):
                return None
            # As in table_grid, allow the detector's padding across a rule
            # only when the reading still belongs to this cell alone.
            x, y, r, b = obj["box"]
            overlap = max(0, min(r, xs[j + 1]) - max(x, xs[j])) * max(0, min(b, ys[i + 1]) - max(y, ys[i]))
            if r <= x or b <= y or overlap < 0.78 * (r - x) * (b - y):
                return None
            stamp = obj.get("evidence", {}).get("text", {})
            seq, ms = stamp.get("seq"), stamp.get("ms")
            if (
                type(seq) is not int or not obj.get("since", 0) <= seq <= state["seq"]
                or type(ms) not in (int, float) or not 0 <= state["ms"] - ms <= 1200
            ):
                return None
            batch.add((seq, ms))
            used.add(ids[0])
        cells[i, j] = (text, cell["ink"], cell["header"], cell.get("entry", False))
    if len(batch) != 1 or len(cells) != (len(xs) - 1) * (len(ys) - 1):
        return None
    for uid in visible.keys() - used:
        x, y, r, b = visible[uid]["box"]
        if x < xs[-1] and r > xs[0] and y < ys[-1] and b > ys[0]:
            return None
    return batch.pop(), cells


class SameTable:
    """A single-use post-write pixel witness, bounded by the original checkpoint."""

    def __init__(self, box):
        self.box = box
        self.crop = self.reference = self.gap = None
        self.times = {}

    @classmethod
    def prepare(cls, grid):
        layout = _layout(grid)
        return cls(layout[0]) if layout else None

    def advance(self, state, image, *, baseline=False):
        x, y, r, b = self.box
        seq, ms = state["seq"], state["ms"]
        if (
            image is None or image.shape != (state["height"], state["width"], 3) or image.dtype != np.uint8
            or not (0 <= x < r <= state["width"] and 0 <= y < b <= state["height"])
        ):
            return False
        patch = image[y:b, x:r]
        if baseline:
            if self.times:
                return False
            self.crop = patch.copy()
        elif (
            state.get("reset") or seq - 1 not in self.times or seq in self.times
            or not 0 < ms - self.times[seq - 1] <= 250 or not np.array_equal(self.crop, patch)
        ):
            return False
        self.times[seq] = ms
        return True

    def observe(self, state, grid, proof, signature, values):
        """Return 'hold' only for repeats of the same strictly incomplete batch."""
        if not signature and proof.first is None:
            return "waiting"
        layout = _layout(grid)
        if not layout or layout[0] != self.box:
            return None
        reading = _publication(state, grid)
        if not reading or self.times.get(reading[0][0]) != reading[0][1]:
            return None
        stamp, cells = reading
        complete = signature == proof.signature and values == proof.expected
        if self.reference is None:
            if not complete or proof.first is not None or any(not v[0] and v[1] for v in cells.values()):
                return None
            self.reference = stamp, layout, cells
            return "full"
        first, original, prior = self.reference
        if layout != original or proof.first != first[0]:
            return None
        if complete:
            if cells != prior or (self.gap and stamp[0] <= self.gap[0]):
                return None
            return "full"
        if stamp[0] <= first[0] or (self.gap and self.gap != (stamp[0], cells)):
            return None
        _, _, _, columns, rows = layout
        affected = set()
        for (i, j), old in prior.items():
            current = cells[i, j]
            if current == old:
                continue
            if (
                i in rows or j != columns[-1] or not old[0] or not old[1] or not old[2]
                or current != ("", *old[1:])
                or any(not prior[i, k][0] for k in columns[:-1])
            ):
                return None
            affected.add(i)
        kept = tuple(item for item in proof.signature if item[3] not in affected)
        if (
            not affected or signature != kept or proof.token[1:3] not in values
            or any(proof.expected[key] != value for key, value in values.items())
        ):
            return None
        self.gap = stamp[0], cells
        return "hold"
