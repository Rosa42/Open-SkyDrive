"""Isolated geometry-only readback. Never an observation for editing or planning."""

import numpy as np
from freefall.perception import table_grid as tg

if __package__:
    from .field_readback import _layout
    from .field_recovery import _reading, _identity, _signature
    from .field_unchanged import _prior, _current
else:
    from field_readback import _layout
    from field_recovery import _reading, _identity, _signature
    from field_unchanged import _prior, _current


def _fields(grid):
    if __package__:
        from .field_transfer import get_fields
    else:
        from field_transfer import get_fields
    return get_fields(grid)


def _cells(table):
    xs, ys = table["x_edges"], table["y_edges"]
    cells = {}
    if (
        len(xs) != table["cols"] + 1
        or len(ys) != table["rows"] + 1
        or table["box"] != [xs[0], ys[0], xs[-1], ys[-1]]
        or any(a >= b for edges in (xs, ys) for a, b in zip(edges, edges[1:]))
    ):
        return None
    for c in table["cells"]:
        i, j = c["row"], c["col"]
        if (
            not 0 <= i < table["rows"]
            or not 0 <= j < table["cols"]
            or (i, j) in cells
            or c["box"] != [xs[j], ys[i], xs[j + 1], ys[i + 1]]
            or c["header"] != (i in table["header_rows"] or j in table["header_cols"])
        ):
            return None
        cells[i, j] = c
    return cells if len(cells) == table["rows"] * table["cols"] else None


def _boundaries(coarse, fine):
    result = []
    for edge in coarse:
        hits = [i for i, p in enumerate(fine) if abs(edge - p) <= 3]
        if len(hits) != 1 or result and hits[0] <= result[-1]:
            return None
        result.append(hits[0])
    return result


def _expand(local, index, core, band, *, gutter):
    cells = _cells(local)
    if (
        not cells
        or not local["partial"]
        or local["ambiguous"]
        or local["header_cols"]
        or not tg._refines(local, index, merged=True)
    ):
        return None
    # The gutter must be independently blank and outside the indexed panel.
    # A small exposed terminal sliver remains a veto if it carries text.
    edges = tg._separate_panel(local, index, merged=True)
    if (len(edges) != len(local["x_edges"])) != gutter:
        return None
    left, right = index["x_edges"][0], index["x_edges"][-1]
    core_x = [x for x in edges if left - 3 <= x <= right + 3]
    cols = _boundaries(core_x, index["x_edges"])
    rows = _boundaries(local["y_edges"], index["y_edges"])
    if (
        not cols
        or not rows
        or cols[0] != 0
        or cols[-1] != index["cols"]
        or rows[0] != max(index["header_rows"]) + 1
        or rows[-1] != index["rows"]
        or len(edges) - len(core_x) > 1
    ):
        return None
    split = [k for k, (a, b) in enumerate(zip(rows, rows[1:])) if b - a > 1]
    if (
        len(split) != 1
        or tuple(rows[split[0] : split[0] + 2]) != band
        or local["header_rows"] != ([] if gutter else split)
    ):
        return None
    start = local["x_edges"].index(core_x[0])
    content = []
    for i, (top, bottom) in enumerate(zip(rows, rows[1:])):
        for j, (l, r) in enumerate(zip(cols, cols[1:])):
            coarse = cells[i, j + start]
            if coarse["ambiguous"]:
                return None
            parts = [core[k, m] for k in range(top, bottom) for m in range(l, r)]
            # In a merged header require every contributing fine reading,
            # on both axes and all body columns. No inferred missing words.
            if i in split and any(not c["ink"] or not c["text"] for c in parts):
                return None
            ids = [uid for c in parts for uid in c["text_ids"]]
            if (
                len(ids) != len(set(ids))
                or sorted(ids) != sorted(coarse["text_ids"])
                or coarse["ink"] != any(c["ink"] for c in parts)
                or bool(coarse["text"]) != bool(ids)
            ):
                return None
            content.append((coarse["text"], tuple(coarse["text_ids"]), coarse["ink"]))
        for edge in edges:
            if left - 3 <= edge <= right + 3:
                continue
            j = local["x_edges"].index(edge) - int(edge > right)
            extra = cells[i, j]
            if extra["text"] or extra["text_ids"] or extra["ambiguous"]:
                return None
    return rows, cols, content


def agreement(index, tables):
    """Two independently measured incomplete crops share one exact in-table partition."""
    if (
        len(tables) != 2
        or not _layout(index)
        or not index.get("body_box")
        or not index["partial"]
        or {t["reason"] for t in tables} != {"observed", "unclassified"}
    ):
        return False
    core = _cells(index)
    if not core or any(
        c["ambiguous"] or len(c["text_ids"]) != int(bool(c["text"])) or c["text"] and not c["ink"]
        for c in core.values()
    ):
        return False
    clean, wide = sorted(tables, key=lambda t: t["reason"] != "observed")
    band = tg._merged_band(wide, index)
    if not band:
        return False
    wide_reading = _expand(wide, index, core, band, gutter=True)
    return bool(wide_reading and wide_reading == _expand(clean, index, core, band, gutter=False))


def fresh(state, index, previous_seq, previous_ms):
    """One direct OCR publication after dispatch, no recycled or moving words."""
    if not _current(state) or any(index.get("source", {}).get(k) != state[k] for k in ("seq", "ms", "stream", "epoch")):
        return None
    seen = set()
    for o in state["objects"]:
        if not o.get("text"):
            continue
        rect = o.get("box")
        if not rect or tg._area(rect) <= 0 or o["id"] in seen:
            return None
        seen.add(o["id"])
    # Apply the existing full publication check. It excludes detector
    # padding only in a blank corner with the caption centered outside.
    # Use only this batch, never read text back from the pre-write view.
    publication = _prior(state, index)
    if publication and publication[0][0] > previous_seq and publication[0][1] > previous_ms:
        return publication[0]


def measured(image, state, measurement, prior, previous_seq, previous_ms, conflicts):
    """Consume only the complete set from the same failed geometric comparison."""
    if (
        len(conflicts) != 1
        or measurement is None
        or measurement[0] is not image
        or len(measurement[2]) != 2
        or state.get("reset")
        or not prior
        or state["ms"] - previous_ms > 3600
    ):
        return None
    owner, frame, source, index, tables = conflicts[0]
    if owner is not image or frame is not state or source is not measurement:
        return None
    h, w = image.shape[:2]
    if (h, w) != (state["height"], state["width"]):
        return None
    if _layout(index) != prior or not fresh(state, index, previous_seq, previous_ms):
        return None
    return index if agreement(index, tables) else None


class Witness:
    """Bound to one existing dispatched checkpoint. No reconstructed fields escape.

    Capture alongside the normal preview. Run check only instead of the normal
    non-direct recovery check. On None, run the ORIGINAL recovery unmodified.
    A returned status has consumed this tick and must never pre-plan or pause.
    """

    @classmethod
    def capture(cls, proof, state, grid, speech):
        layout = _layout(grid)
        if (
            not layout
            or proof is None
            or not proof.numbers
            or not proof.table
            or proof.unchanged
            or proof.token[0] not in ("assign", "copy", "adjust")
            or proof.identity != _identity(state, speech)
            or not speech.ready
            or not hasattr(speech, "revision")
            or proof.epoch != state["epoch"]
            or proof.ms != state["ms"]
            or proof.seq != state["seq"]
            or proof.table.box != layout[0]
            or proof.signature != _signature(_fields(grid))
            or not _current(state)
            or not _prior(state, grid)
            or any(grid.get("source", {}).get(k) != state[k] for k in ("seq", "stream", "epoch", "ms"))
        ):
            return None
        self = cls()
        self.layout = layout
        self.owner = proof
        self.numbers = proof.numbers
        self.revision = speech.revision
        self.last = None
        self.closed = False
        return self

    def check(self, proof, image, state, speech, ordinary, measurement, *, direct=False, conflicts=()):
        if self.closed:
            return None
        self.closed = True
        nums = self.numbers
        if (
            direct
            or proof is not self.owner
            or nums is not proof.numbers
            or not nums.started
            or not nums.patches
            or proof.identity != _identity(state, speech)
            or not speech.ready
            or self.revision != speech.revision
            or proof.epoch + 1 != state["epoch"]
            or state.get("reset")
            or not 0 < state["ms"] - proof.ms <= 3600
            or state["ms"] > state.get("expires_ms", state["ms"])
            or not 0 < state["ms"] - nums.ms <= 250
            or nums.seq + 1 != state["seq"]
            or not measurement
            or measurement[0] is not image
        ):
            return None
        if ordinary.get("reason") != "competing_grids" or not ordinary.get("ambiguous"):
            if self.last is None and proof.first is None:
                self.closed = False
            return None
        if proof.first != (self.last[0][0] if self.last else None):
            return None
        grid = measured(image, state, measurement, self.layout, proof.seq, proof.ms, conflicts)
        if not grid or _layout(grid) != self.layout:
            return None
        fields = _fields(grid)
        target = fields.get(proof.token[1:3])
        if not target:
            return None
        current = _signature(fields)
        stamp = nums.read(state, grid, proof.signature, current, target)
        if not stamp or stamp != fresh(state, grid, proof.seq, proof.ms):
            return None
        # Require the affected index patch on this frame too. Checkpoint.check
        # will also advance its own continuity ledger and compare all values.
        missing = {old[3] for old, new in zip(proof.signature, current) if old != new}
        if len(missing) != 1:
            return None
        (x, y, r, b), origin = nums.patches[missing.pop()]
        if not np.array_equal(image[y:b, x:r], origin):
            return None
        # Read the target and both semantic labels in this exact publication.
        anchors = {(target["row"], grid["header_cols"][-1]), (grid["header_rows"][-1], target["col"])}
        titles = [c for c in grid["cells"] if (c["row"], c["col"]) in anchors]
        if len(titles) != 2 or any(_reading(state, c) != stamp for c in titles):
            return None
        if self.last and (current != self.last[1] or stamp[0] < self.last[0][0] or stamp[1] < self.last[0][1]):
            return None
        result = proof.check(state, speech, fields, grid, image=image)
        if result == "wait" and proof.first == stamp[0]:
            self.last = (stamp, current)
            self.closed = False
        return result
