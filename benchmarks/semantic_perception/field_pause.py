"""Bounded re-identification of a stationary, fully labeled form after OCR loss.

The pixel digest can veto continuity but cannot attest to field identity. Two
independent new readings must also reproduce the complete spatial register.
No pointer target, model choice or image is retained.
"""

from dataclasses import dataclass
from hashlib import sha256
from collections import Counter

if __package__:
    from .field_readback import _column_omitted, _layout, _publication
    from .field_recovery import _reading, _reappeared_index, _signature
else:
    from field_readback import _column_omitted, _layout, _publication
    from field_recovery import _reading, _reappeared_index, _signature


def _identity(state, speech):
    return (state.get("stream"), state.get("width"), state.get("height"), getattr(speech, "discontinuities", 0))


def _digest(image, box):
    left, top, right, bottom = box
    if not (0 <= left < right <= image.shape[1] and 0 <= top < bottom <= image.shape[0]):
        return None
    return sha256(image[top:bottom, left:right].tobytes()).digest()


def _register(grid):
    # Match the existing row-name case normalization. Never normalize an
    # index, a column heading, a number, or text inside a destination.
    row_names = grid["header_cols"][-1]
    return tuple(
        (
            tuple(c["box"]),
            c["text"].casefold() if c["col"] == row_names and c["row"] not in grid["header_rows"] else c["text"],
            c["entry"],
            c["ink"],
        )
        for c in grid["cells"]
    )


def _sample(state, grid, fields, fingerprint, *, receipt=None):
    rows, cols = fingerprint
    if state["ms"] > state.get("expires_ms", state["ms"]):
        return None
    if len(fields) != len(rows) * len(cols) or any((r, c) not in fields for r in rows for c in cols):
        return None
    if any(not (c["text"] or c["entry"]) or (c["text"] and c["entry"]) for c in fields.values()):
        return None
    names = {x.casefold() for x in (*rows, *cols)}
    if len(names) != len(rows) + len(cols):
        return None
    anchors = [c["text"].casefold() for c in grid["cells"] if c["header"] and c["text"].casefold() in names]
    if len(anchors) != len(names) or set(anchors) != names:
        return None
    objects = {o["id"]: o for o in state["objects"] if "id" in o}
    stamps = set()
    for c in grid["cells"]:
        if c["ambiguous"] or (c["text"] and not c.get("text_ids")):
            return None
        for uid in c.get("text_ids", ()):
            obj = objects.get(uid, {})
            clock = obj.get("evidence", {}).get("text", {})
            seq, ms = clock.get("seq"), clock.get("ms")
            if (
                obj.get("status") not in ("observed", "tracked")
                or not obj.get("text")
                or any(clock[k] != state[k] for k in ("stream", "epoch") if k in clock)
                or type(seq) is not int
                or not 0 <= obj.get("since", 0) <= seq <= state["seq"]
                or type(ms) not in (float, int)
                or not (0 <= ms <= state["ms"])
                or (state["ms"] > ms + 1200 and (seq, ms) != receipt)
            ):
                return None
            stamps.add((seq, ms))
    return stamps.pop() if len(stamps) == 1 else None


@dataclass
class Panel:
    identity: tuple
    epoch: int
    seq: int
    ms: float
    box: tuple
    digest: bytes
    register: tuple
    fingerprint: tuple
    first: tuple | None = None
    last: tuple | None = None
    fragment_seen: bool = False
    signature: tuple = ()
    clocks: dict | None = None
    column_first: tuple | None = None

    def _column_sample(self, state, grid, fields, stamp):
        # This extra path never crosses a reset, even one accepted by follows().
        # Both batches must have been captured on the unchanged surface.
        if (
            not self.clocks or self.clocks.get(stamp[0]) != stamp[1]
            or self.fragment_seen or not self.signature
            or any(not all(row) or not all(column) for _, row, column, _, _ in self.signature)
        ):
            return None
        layout = _layout(grid)
        if not layout or layout[0] != self.box or len(layout[3]) != 2 or len(layout[4]) != 2:
            return None
        packet = _publication(state, grid)
        if not packet or packet[0] != stamp:
            return None
        return stamp, layout, packet[1], _signature(fields)

    def _lost_column(self, state, grid, fields, stamp):
        if (
            not self.column_first or self.column_first[0] != self.first
            or stamp[0] <= self.first[0] or stamp[1] <= self.first[1]
        ):
            return False
        current = self._column_sample(state, grid, fields, stamp)
        _, layout, prior, original = self.column_first
        return bool(
            current and current[1] == layout
            and _column_omitted(layout, prior, current[2], original, current[3], None)
        )

    def _same_register(self, state, grid, fields, observed):
        if observed == self.register:
            return True
        if not self.signature or len(observed) != len(self.register):
            return False
        # A directly re-read auxiliary letter can confirm continuity.
        # Do not import that letter into the frozen layout or infer an address.
        differences = [(a, b) for a, b in zip(self.register, observed) if a != b]
        if len(differences) != 1:
            return False
        (box, old, entry, ink), updated = differences[0]
        if old or entry or not ink or updated != (box, updated[1], entry, ink):
            return False
        header = _reappeared_index(self.signature, _signature(fields), grid)
        if not header or tuple(header["box"]) != box or updated[1] != header["text"]:
            return False
        # A crop can have vertical padding around a thin header. Its
        # centre must still be unique inside the original column and row.
        l, t, r, b = box
        rows = []
        for obj in state["objects"]:
            if not obj.get("text") or not obj.get("box"):
                continue
            x, y, u, v = obj["box"]
            if l <= (x + u) / 2 < r and t <= (y + v) / 2 < b:
                rows.append(obj)
        if len(rows) != 1 or rows[0].get("id") != header["text_ids"][0]:
            return False
        x, y, u, v = rows[0]["box"]
        if abs(x + u - l - r) > (r - l) * 0.4 or abs(y + v - t - b) > (b - t) * 0.4:
            return False
        pad = (b - t) // 5
        reading = _reading(state, dict(header, box=(l, t - pad, r, b + pad)))
        return bool(reading and reading[0] > self.seq and reading[1] > self.ms)

    def delivery(self, state, sample, accepted, rows):
        """A current OCR receipt may be checked before the next frame.

        Account for every line inside the frozen region, including a
        rejected line or competing transcript on the same track. This view
        is only for check(), never for selection or execution.
        """
        if (
            not accepted
            or (sample.stream, sample.epoch) != (state["stream"], state["epoch"])
            or not self.seq < sample.seq <= state["seq"]
            or not self.ms < sample.ms <= state["ms"] <= sample.ms + 1200
        ):
            return None
        stamp = dict(seq=sample.seq, ms=sample.ms)
        if any(o.get("evidence", {}).get("text") != stamp for o in accepted):
            return None

        def lines(items):
            result = Counter()
            for row in items:
                if not row.get("text") or len(row.get("box", ())) != 4:
                    return None
                x, y, r, b = row["box"]
                cx, cy = (x + r) / 2, (y + b) / 2
                l, t, u, v = self.box
                if l <= cx < u and t <= cy < v:
                    cell = next(
                        (rect for rect, *_ in self.register if rect[0] <= cx < rect[2] and rect[1] <= cy < rect[3]),
                        None,
                    )
                    if not cell:
                        return None
                    result[cell, " ".join(row["text"].split())] += 1
            return result

        current = lines(accepted)
        if current and current == lines(rows):
            return dict(state, objects=list(accepted))
        return None

    def unchanged(self, image, state, speech):
        same = (
            self.identity == _identity(state, speech)
            and image is not None
            and image.shape[:2] == (state["height"], state["width"])
            and state["seq"] > self.seq
            and 0 < state["ms"] - self.ms <= 2400
            and _digest(image, self.box) == self.digest
        )
        if self.clocks:
            q, ms = state["seq"], state["ms"]
            last = next(reversed(self.clocks))
            if not same or state.get("reset") or self.epoch != state.get("epoch"):
                self.clocks = None
            elif q == last + 1 and 0 < ms - self.clocks[last] <= 250 and len(self.clocks) < 32:
                self.clocks[q] = ms
            elif (q, ms) != (last, self.clocks[last]):
                self.clocks = None
        return same

    def follows(self, image, state, speech):
        if not self.unchanged(image, state, speech):
            return False
        if state.get("reset") or state["phase"] == "baseline":
            if not (
                state.get("reset") == "time_gap"
                and state["epoch"] == self.epoch + 1
                and state["seq"] == self.seq + 1
                and 250 < state["ms"] - self.ms <= 600
            ):
                return False
            self.epoch = state["epoch"]
        self.last = state["seq"], state["ms"]
        return self.epoch == state["epoch"]

    def check(self, image, state, speech, grid, fields):
        if (
            not self.last
            or self.epoch != state["epoch"]
            or state["seq"] != self.last[0] + 1
            or not self.last[1] < state["ms"]
            or not self.unchanged(image, state, speech)
        ):
            return "stale"
        self.last = state["seq"], state["ms"]
        if (
            grid.get("reason") == "unclassified"
            and grid.get("partial") is True
            and not fields
            and not any(grid.get(k) for k in ("header_cols", "header_rows", "body_box", "ambiguous"))
        ):
            # An unclassified fragment has no indexed geometry. The original
            # pixels are still identical. Allow one missed observation only,
            # and require two entirely new full reads after it.
            names = {box: text for box, text, _, _ in self.register}
            if self.fragment_seen or any(
                c["text"] and tuple(c["box"]) in names and names[tuple(c["box"])] != c["text"]
                for c in grid.get("cells", ())
            ):
                return "stale"
            self.first = None
            self.fragment_seen = True
            return "wait"
        if grid.get("box") and tuple(grid["box"]) != self.box:
            return "stale"
        same = False
        if grid.get("cells") and grid.get("header_cols"):
            # Missing crops can wait. A positive contradiction cannot be
            # erased by a later reappearance of the old contents.
            old = {box: text for box, text, _, _ in self.register}
            observed = _register(grid)
            same = self._same_register(state, grid, fields, observed)
            if not same and any(text and box in old and old[box] != text for box, text, _, _ in observed):
                return "stale"
        # An unchanged, previously verified publication can age out while
        # awaiting OCR. It can neither start a proof nor count as a second
        # read. The entire register, pixels and original deadline still apply.
        stamp = _sample(state, grid, fields, self.fingerprint, receipt=self.first)
        if not stamp or not (self.seq < stamp[0] and self.ms < stamp[1]):
            self.first = None
            self.column_first = None
            return "wait"
        if not same:
            if self._lost_column(state, grid, fields, stamp):
                return "verified"
            return "stale"
        if self.first and stamp[0] > self.first[0] and stamp[1] > self.first[1]:
            return "verified"
        if self.first and stamp != self.first:
            return "stale"
        if self.first is None and observed == self.register:
            packet = self._column_sample(state, grid, fields, stamp)
            if packet and packet[3] == self.signature and all(v[0] or not v[1] for v in packet[2].values()):
                self.column_first = packet
        self.first = stamp
        return "wait"


def capture(image, state, speech, grid, fields, fingerprint):
    if (
        image is None
        or not all(state.get(k) is not None for k in ("stream", "width", "height", "epoch"))
        or image.shape[:2] != (state["height"], state["width"])
        or not grid.get("box")
        or not _sample(state, grid, fields, fingerprint)
    ):
        return None
    box = tuple(grid["box"])
    digest = _digest(image, box)
    if digest is None:
        return None
    return Panel(
        _identity(state, speech), state["epoch"], state["seq"], state["ms"], box, digest, _register(grid), fingerprint,
        signature=_signature(fields) if len(grid.get("header_rows", ())) == 2 else (),
        clocks={state["seq"]: state["ms"]} if _layout(grid) else None,
    )
