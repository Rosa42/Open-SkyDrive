"""Evidence that one intervening OCR batch only omitted non-target row names."""

import numpy as np
from freefall.perception.table_grid import analyze_table

from . import field_delivery


def _layout(grid):
    if (
        not grid
        or grid.get("reason") != "observed"
        or grid.get("ambiguous")
        or len(grid.get("header_cols", ())) < 2
        or len(grid.get("header_rows", ())) < 2
        or not grid.get("x_edges")
        or not grid.get("y_edges")
        or not grid.get("box")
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
            cell["ambiguous"]
            or (i, j) in cells
            or not 0 <= i < len(ys) - 1
            or not 0 <= j < len(xs) - 1
            or list(cell["box"]) != [xs[j], ys[i], xs[j + 1], ys[i + 1]]
        ):
            return None
        text, ids = cell["text"], cell["text_ids"]
        if len(ids) != int(bool(text)):
            return None
        if text:
            obj = visible.get(ids[0])
            if (
                ids[0] in used
                or not cell["ink"]
                or not obj
                or obj["text"] != text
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
                type(seq) is not int
                or not obj.get("since", 0) <= seq <= state["seq"]
                or type(ms) not in (int, float)
                or not 0 <= state["ms"] - ms <= 1200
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
        self.tracks = self.last_fragment = self._staged = None

    @classmethod
    def prepare(cls, grid):
        layout = _layout(grid)
        return cls(layout[0]) if layout else None

    def _patch(self, state, image):
        x, y, r, b = self.box
        if (
            image is None
            or image.shape != (state["height"], state["width"], 3)
            or image.dtype != np.uint8
            or not (0 <= x < r <= state["width"] and 0 <= y < b <= state["height"])
        ):
            return None
        return image[y:b, x:r]

    def _continuous(self, state, patch):
        seq, ms = state["seq"], state["ms"]
        return (
            not state.get("reset")
            and ms <= state.get("expires_ms", ms)
            and seq - 1 in self.times
            and seq not in self.times
            and 0 < ms - self.times[seq - 1] <= 250
            and np.array_equal(self.crop, patch)
        )

    def advance(self, state, image, *, baseline=False):
        seq, ms = state["seq"], state["ms"]
        patch = self._patch(state, image)
        if patch is None:
            return False
        if baseline:
            if self.times:
                return False
            self.crop = patch.copy()
        elif not self._continuous(state, patch):
            return False
        self.times[seq] = ms
        return True

    def submit(self, state, sample, accepted, rows):
        """One tick only. No observations are injected into the public state."""
        self._staged = None
        try:
            self._staged = field_delivery.stage(self, state, sample, accepted, rows)
        except (AttributeError, TypeError, ValueError, KeyError, IndexError):
            return

    def delivered(self, state, grid, image, proof, measurement=None):
        """Offer an independent complete reading only to this exact checkpoint."""
        staged, self._staged = self._staged, None
        if (
            not staged
            or not self.reference
            or proof.table is not self
            or proof.first != self.reference[0][0]
            or getattr(proof, "unchanged", None) is not None
            or state["epoch"] != proof.epoch + 1
            or not 0 < state["ms"] - proof.ms <= 3600
            or state["stream"] != proof.identity[0]
            or not self._continuous(state, self._patch(state, image))
        ):
            return None
        from .field_recovery import _observed, _signature
        from .field_transfer import get_fields

        try:
            incoming = field_delivery.read(staged, self, state, grid, _layout(grid))
            if not incoming:
                return None
            view, stamp = incoming
            fresh = analyze_table(image, view, measurement=measurement)
            _, layout, original = self.reference
            if _layout(fresh) != layout or _publication(view, fresh) != (stamp, original):
                return None
            fields = get_fields(fresh)
            if _signature(fields) != proof.signature or _observed(fields) != proof.expected:
                return None
            return view, fresh, fields
        except (AttributeError, TypeError, ValueError, KeyError, IndexError):
            return None

    def observe(self, state, grid, proof, signature, values):
        """Allow a projection loss on the first stamp and at most one incomplete new batch."""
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
            self.tracks = {(c["row"], c["col"]): tuple(c["text_ids"]) for c in grid["cells"]}
            return "full"
        first, original, prior = self.reference
        if layout != original or proof.first != first[0]:
            return None
        if complete:
            if cells != prior or (self.gap and stamp[0] <= self.gap[0]):
                return None
            return "full"
        if stamp == first:
            # The same publication may lose projected rows, but an item it
            # retained must still be bound to its original text identity.
            if any(c["text"] and tuple(c["text_ids"]) != self.tracks[c["row"], c["col"]] for c in grid["cells"]):
                return None
        elif stamp[0] <= first[0] or stamp[1] <= first[1]:
            return None
        # The first loss cannot count as a second reading. Only the same
        # missing rows can persist into a single independent OCR sample.
        if self.gap and (self.gap[1] != cells or self.gap[0] not in (first[0], stamp[0])):
            return None
        _, _, _, columns, rows = layout
        affected = set()
        for (i, j), old in prior.items():
            current = cells[i, j]
            if current == old:
                continue
            if (
                i in rows
                or j != columns[-1]
                or not old[0]
                or not old[1]
                or not old[2]
                or current != ("", *old[1:])
                or any(not prior[i, k][0] for k in columns[:-1])
            ):
                return None
            affected.add(i)
        kept = tuple(item for item in proof.signature if item[3] not in affected)
        if (
            not affected
            or signature != kept
            or proof.token[1:3] not in values
            or any(proof.expected[key] != value for key, value in values.items())
        ):
            return None
        fragment = field_delivery.fragment(state, grid)
        if self.gap and self.gap[0] == stamp[0] and self.last_fragment != fragment:
            return None
        self.gap = stamp[0], cells
        self.last_fragment = fragment
        return "hold"


class ColumnCheck:
    """Verify a second read missing one unrelated, redundant interior column index.

    This never supplies an address. It consumes direct labels and an unbroken
    post-write image witness only. It cannot combine with a row exception.
    """

    def __init__(self, table):
        self.table = table
        self.sample = None

    def check(self, state, grid, proof, signature, values):
        if self.sample is None and (signature != proof.signature or values != proof.expected):
            return "pending" if proof.first is None else None
        layout = _layout(grid)
        if not layout or layout[0] != self.table.box or len(layout[3]) != 2 or len(layout[4]) != 2:
            return None
        packet = _publication(state, grid)
        if not packet or self.table.times.get(packet[0][0]) != packet[0][1]:
            return None
        stamp, cells = packet
        if stamp[0] <= proof.seq or stamp[1] <= proof.ms:
            return None
        if self.sample is None:
            if (
                proof.first is not None
                or len(signature) != len(values)
                or any(not v[0] and v[1] for v in cells.values())
            ):
                return None
            self.sample = stamp, layout, cells
            return "pending"
        first, geometry, prior = self.sample
        if proof.first != first[0] or layout != geometry or values != proof.expected:
            return None
        if stamp == first and cells == prior and signature == proof.signature:
            return "pending"
        if stamp[0] <= first[0] or stamp[1] <= first[1] or len(signature) != len(proof.signature):
            return None
        ok = _column_omitted(layout, prior, cells, proof.signature, signature, proof.token[1:3])
        return "verified" if ok else None


def _column_omitted(layout, prior, cells, original, signature, protected):
    """Exactly one interior, redundant letter is unread. No value is inferred."""
    if cells.keys() != prior.keys() or len(signature) != len(original) or len(layout[4]) != 2:
        return False
    missing = [k for k, v in cells.items() if v != prior[k]]
    if len(missing) != 1:
        return False
    i, j = key = missing[0]
    upper, lower = layout[4]
    if i != upper or upper + 1 != lower or cells[key] != ("", True, True, False):
        return False
    columns = {}
    for old, new in zip(original, signature, strict=True):
        k, _, labels, _, col = old
        if (
            len(labels) != 2
            or labels[-1] != k[1]
            or not any(c.isalpha() for c in labels[1])
            or not labels[0].isascii()
            or not labels[0].isupper()
            or len(labels[0]) != 1
            or columns.setdefault(col, labels) != labels
            or prior.get((upper, col)) != (labels[0], True, True, False)
            or prior.get((lower, col)) != (labels[1], True, True, False)
        ):
            return False
        if col == j:
            if k == protected or new != (*old[:2], ("", labels[1]), *old[3:]):
                return False
        elif old != new:
            return False
    if (
        not {j - 1, j, j + 1} <= columns.keys()
        or len(set(columns.values())) != len(columns)
        or len({ord(v[0]) - col for col, v in columns.items()}) != 1
        or len({v[1].casefold() for v in columns.values()}) != len(columns)
    ):
        return False
    return True
