"""Reacquire a labeled form after an acknowledged, slow keyboard transaction.

Pixel continuity can preserve an observation but never supplies a field
value, address, input location or authorization.
"""

from dataclasses import dataclass

import numpy as np

from . import field_index, numeric_text
from .field_literal import Literal
from .field_readback import ColumnCheck, SameTable
from .field_rescan import Rescan
from .field_unchanged import Unchanged


def _signature(fields):
    return tuple((k, tuple(c["row_labels"]), tuple(c["column_labels"]), c["row"], c["col"]) for k, c in fields.items())


def _observed(fields):
    return {k: (numeric_text(v["text"]), v["entry"]) for k, v in fields.items()}


def _identity(state, speech):
    return (state["stream"], state["width"], state["height"], getattr(speech, "discontinuities", 0))


def _reading(state, cell):
    """One current, independent, directly located OCR observation."""
    if cell.get("ambiguous") or not cell.get("ink") or len(cell.get("text_ids", ())) != 1:
        return None
    matches = [o for o in state["objects"] if o["id"] == cell["text_ids"][0]]
    if len(matches) != 1:
        return None
    obj = matches[0]
    if obj.get("status") not in ("observed", "tracked") or obj.get("text") != cell["text"] or not obj.get("box"):
        return None
    l, t, r, b = cell["box"]
    x, y, u, v = obj["box"]
    if not (l <= x < u <= r and t <= y < v <= b):
        return None
    stamp = obj.get("evidence", {}).get("text", {})
    seq, ms = stamp.get("seq"), stamp.get("ms")
    if (
        type(seq) is int
        and obj.get("since", 0) <= seq <= state["seq"]
        and type(ms) in (int, float)
        and 0 <= state["ms"] - ms <= 1200
    ):
        return seq, ms
    return None


def _headers(grid):
    if (
        not grid
        or grid.get("reason") != "observed"
        or grid.get("ambiguous")
        or len(grid.get("header_cols", ())) != 2
        or len(grid.get("header_rows", ())) != 2
    ):
        return {}
    cells = [c for c in grid["cells"] if c["header"] and c["col"] in grid["header_cols"]]
    result = {(c["row"], c["col"]): c for c in cells}
    return result if len(result) == len(cells) else {}


@dataclass
class _NumberContinuity:
    """Narrow exception for a lost redundant number. Never fill a transcript."""

    columns: tuple
    patches: dict
    seq: int
    ms: float
    batch_ms: float | None = None
    started: bool = False
    literal: Literal | None = None

    def advance(self, state, image, *, baseline=False):
        if (
            self.started == baseline
            or state["seq"] != self.seq + 1
            or state["ms"] <= self.ms
            or (not baseline and (state.get("reset") or state["ms"] - self.ms > 350))
            or image is None
            or image.shape != (state["height"], state["width"], 3)
            or image.dtype != np.uint8
        ):
            self.patches.clear()
            return
        if self.literal and ((not baseline and state["ms"] - self.ms > 250) or not self.literal.same(state, image)):
            self.patches.clear()
            return
        self.started = True
        self.seq, self.ms = state["seq"], state["ms"]
        for row, (box, prior) in list(self.patches.items()):
            x, y, r, b = box
            if not np.array_equal(prior, image[y:b, x:r]):
                del self.patches[row]
        if self.literal and self.literal.row not in self.patches:
            self.patches.clear()

    def read(self, state, grid, before, after, target):
        if not self.patches or len(before) != len(after):
            return None
        headers = _headers(grid)
        if not headers or tuple(grid["header_cols"]) != self.columns:
            return None
        missing = set()
        for old, new in zip(before, after):
            if old == new:
                continue
            if old[0] != new[0] or old[2:] != new[2:] or new[1] != ("", old[1][1]):
                return None
            missing.add(new[3])
        if len(missing) != 1:
            return None
        row = missing.pop()
        if row not in self.patches or any(c[1][0] for c in after if c[3] == row):
            return None
        number, name = (headers.get((row, col)) for col in self.columns)
        if (
            not number
            or not name
            or tuple(number["box"]) != self.patches[row][0]
            or number["text"]
            or number["text_ids"]
            or number["ambiguous"]
            or not number["ink"]
            or any(c[0][0] != name["text"] for c in after if c[3] == row)
            or name["text_ids"] == target["text_ids"]
        ):
            return None
        stamp = _reading(state, target)
        if self.literal and not self.literal.matches(state, grid, row, target, stamp, _reading):
            return None
        return stamp if stamp and stamp == _reading(state, name) else None


def _capture_numbers(state, image, grid, fields, key):
    headers = _headers(grid)
    if not headers or image is None or image.shape != (state["height"], state["width"], 3) or image.dtype != np.uint8:
        return None
    columns = tuple(grid["header_cols"])
    rows = {}
    for (name, label), cell in fields.items():
        index = cell["row_labels"]
        if (
            len(index) != 2
            or index[1] != name
            or not name
            or not label
            or cell.get("ambiguous")
            or len(cell["column_labels"]) != 2
            or not all(cell["column_labels"])
            or cell["column_labels"][-1] != label
            or rows.setdefault(cell["row"], tuple(index)) != tuple(index)
        ):
            return None
    if len(rows) < 3 or max(rows) - min(rows) + 1 != len(rows):
        return None
    patches, offsets, stamps, seen = {}, set(), set(), set()
    variant = None
    for row, (text, name) in rows.items():
        number, title = (headers.get((row, col)) for col in columns)
        if (
            not number
            or not title
            or not text.isascii()
            or not text.isdecimal()
            or len(text) > 9
            or number["text"] != text
            or not any(c.isalpha() for c in name)
        ):
            return None
        if title["text"] != name:
            raw = title["text"]
            if (
                variant
                or row == fields[key]["row"]
                or not raw
                or not raw.isascii()
                or not name.isascii()
                or not raw.isalpha()
                or raw.lower() != name.lower()
            ):
                return None
            variant = row, title
        offsets.add(int(text) - row)
        for cell in (number, title):
            stamp = _reading(state, cell)
            if not stamp or cell["text_ids"][0] in seen:
                return None
            stamps.add(stamp)
            seen.add(cell["text_ids"][0])
        if row == fields[key]["row"]:
            continue
        x, y, r, b = number["box"]
        if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]):
            return None
        patch = image[y:b, x:r]
        if np.max(np.ptp(patch, axis=(0, 1))) <= 12:
            return None
        patches[row] = (tuple(number["box"]), patch.copy())
    if len(offsets) == len(stamps) == 1:
        literal = None
        if variant:
            if len({name.casefold() for _, name in rows.values()}) != len(rows):
                return None
            literal = Literal.prepare(state, grid, image, *variant, fields[key], next(iter(stamps)))
            if not literal:
                return None
        return _NumberContinuity(columns, patches, state["seq"], state["ms"], literal=literal)
    return None


def _reappeared_index(before, after, grid):
    """Only a directly read, previously blank interior column letter may be new."""
    if not grid or len(grid.get("header_rows", [])) != 2 or len(before) != len(after):
        return None
    columns, changed = {}, set()
    for old, new in zip(before, after):
        key, _, labels, _, col = new
        prior = old[2]
        if (
            old[:2] != new[:2]
            or old[3:] != new[3:]
            or len(prior) != 2
            or len(labels) != 2
            or not key[1]
            or prior[1] != key[1]
            or labels[1] != key[1]
            or len(labels[0]) != 1
            or not "A" <= labels[0] <= "Z"
            or columns.setdefault(col, (prior, labels)) != (prior, labels)
        ):
            return None
        if prior != labels:
            if prior[0]:
                return None
            changed.add(col)
    if len(changed) != 1:
        return None
    index = changed.pop()
    if index - 1 not in columns or index + 1 not in columns:
        return None
    letter = columns[index][1][0]
    if any(ord(pair[1][0]) - ord(letter) != col - index for col, pair in columns.items()):
        return None
    headers = [c for c in grid["cells"] if c["row"] == grid["header_rows"][0] and c["col"] == index]
    if len(headers) != 1:
        return None
    header = headers[0]
    if (
        header.get("header")
        and not header.get("ambiguous")
        and header.get("text") == letter
        and len(header.get("text_ids", ())) == 1
    ):
        return header
    return None


@dataclass
class Checkpoint:
    token: tuple
    identity: tuple
    epoch: int
    seq: int
    ms: float
    signature: tuple
    expected: dict
    first: int | None = None
    observed_signature: tuple | None = None
    numbers: _NumberContinuity | None = None
    table: SameTable | None = None
    index: tuple | None = None
    unchanged: Unchanged | None = None
    column: ColumnCheck | None = None
    rescan: Rescan | None = None

    def follows(self, state, speech, image=None):
        valid = (
            state.get("reset") == "time_gap"
            and self.identity == _identity(state, speech)
            and state["epoch"] == self.epoch + 1
            and state["seq"] == self.seq + 1
            and 250 < state["ms"] - self.ms <= 1500
        )
        if self.numbers:
            self.numbers.advance(state, image if valid else None, baseline=True)
        if self.table and (not valid or not self.table.advance(state, image, baseline=True)):
            self.table = None
        if not self.table or state["ms"] > state.get("expires_ms", state["ms"]):
            self.unchanged = None
        if valid and self.table and not self.unchanged and self.token[0] in ("assign", "copy", "adjust"):
            self.column = ColumnCheck(self.table)
        if valid and self.table and self.rescan:
            self.rescan.begin(state, image)
        return valid

    def check(self, state, speech, fields, grid=None, image=None, *, delivered=False):
        if delivered:
            self.unchanged = self.column = None
            if self.numbers and self.numbers.literal:
                self.numbers = None
        if (
            self.identity != _identity(state, speech)
            or state["epoch"] != self.epoch + 1
            or not 0 < state["ms"] - self.ms <= 3600
        ):
            self.unchanged = self.column = None
            return "stale"
        if self.numbers:
            self.numbers.advance(state, image)
        signature = _signature(fields) if fields else ()
        values = _observed(fields) if fields else {}
        literal_stamp = None
        if (
            self.numbers
            and self.numbers.literal
            and (signature or self.first is not None or any(o.get("text") for o in state["objects"]))
        ):
            # A contradictory batch permanently retires this extra witness,
            # even if the old display later returns. Ordinary complete
            # readings retain their original path and independent checks.
            if values == self.expected and (self.first is None or signature == self.observed_signature):
                literal_stamp = self.numbers.read(state, grid, self.signature, signature, fields[self.token[1:3]])
            if not literal_stamp or (self.first is not None and literal_stamp[0] < self.first):
                self.numbers = None
        witness = self.table or (self.column and self.column.table)
        continuous = witness and witness.advance(state, image)
        if self.column:
            status = self.column.check(state, grid, self, signature, values) if continuous else None
            if status == "verified":
                return status
            if not status:
                self.column = None
        if self.table:
            if self.unchanged:
                if continuous:
                    result = self.unchanged.observe(state, grid, image, fields, self, signature, values, _reading)
                    if result:
                        return result
                    # Preparing a witness for a missing old number does not
                    # consume a read. When the first full batch instead reads
                    # every value, it can start the ordinary column check.
                    # Never switch after an incomplete batch supplied evidence.
                    if (
                        self.unchanged.first is None
                        and self.first is None
                        and self.column is None
                        and self.table.reference is None
                        and self.table.gap is None
                        and signature == self.signature
                        and values == self.expected
                    ):
                        column = ColumnCheck(self.table)
                        if column.check(state, grid, self, signature, values) == "pending" and column.sample:
                            self.column = column
                self.unchanged = None
            same = continuous and self.table.observe(state, grid, self, signature, values)
            if same == "hold":
                return "wait"
            if not same:
                if self.table.gap:
                    self.first = None
                self.table = None
        extra = None if signature == self.signature else _reappeared_index(self.signature, signature, grid)
        if self.index and not extra and signature != self.signature and values == self.expected:
            extra = field_index.restored(
                self.index, self.signature, signature, _headers(grid), state, _reading, fields[self.token[1:3]]
            )
        lost_number = signature != self.signature and not extra
        if not fields or (lost_number and not self.numbers) or values != self.expected:
            self.first = None
            return "wait"
        if self.observed_signature != signature:
            self.first = None
            self.observed_signature = signature
        cell = fields[self.token[1:3]]
        if lost_number:
            stamp = literal_stamp or self.numbers.read(state, grid, self.signature, signature, cell)
            if not stamp or stamp[0] <= self.seq or stamp[1] <= self.ms:
                self.first = None
                return "wait"
            if self.first is not None and stamp[0] > self.first and stamp[1] > self.numbers.batch_ms:
                return "verified"
            if self.first is None:
                self.first, self.numbers.batch_ms = stamp
            return "wait"
        visible = {o["id"]: o for o in state["objects"]}
        stamps = []
        ids = cell.get("text_ids", ())
        if not ids:
            return "wait"
        extra_ids = extra["text_ids"] if extra else ()
        for uid in (*ids, *extra_ids):
            obj = visible.get(uid, {})
            text = obj.get("evidence", {}).get("text", {})
            seq, ms = text.get("seq"), text.get("ms")
            if (
                obj.get("status") not in ("observed", "tracked", "moved")
                or (uid in extra_ids and (uid in ids or obj.get("text") != extra["text"] or obj["status"] == "moved"))
                or type(seq) is not int
                or not self.seq < seq <= state["seq"]
                or not isinstance(ms, (int, float))
                or not self.ms < ms <= state["ms"]
            ):
                return "wait"
            stamps.append(seq)
        if extra and len(set(stamps)) != 1:
            self.first = None
            return "wait"
        if stamps:
            if self.first is not None and min(stamps) > self.first:
                return "verified"
            self.first = max(stamps)
        return "wait"


def expectation(state, speech, fields, offer, grid=None, image=None, *, verified_writes=None):
    if offer["kind"] == "finish" or not all(k in state for k in ("stream", "width", "height", "epoch")):
        return None
    key = offer["row"], offer["column"]
    before = _observed(fields)
    if key not in before or (before[key][0] == offer["value"] and not before[key][1]):
        return None
    expected = offer["value"]
    if offer["kind"] == "sum":
        nums = [v for (r, c), (v, _) in before.items() if c == key[1] and r != key[0]]
        if not nums or any(not n.isdecimal() for n in nums):
            return None
        expected = str(sum(map(int, nums)))
    before[key] = (expected, False)
    signature = _signature(fields)
    unchanged = None
    if (
        verified_writes
        and offer["kind"] == "copy"
        and expected.isascii()
        and expected.isdecimal()
        and len(offer["token"]) == 5
        and offer["token"][:4] == ("copy", *key, expected)
    ):
        unchanged = Unchanged.prepare(state, grid, image, fields, key, verified_writes, _reading)
    proof = Checkpoint(
        offer["token"],
        _identity(state, speech),
        state["epoch"],
        state["seq"],
        state["ms"],
        signature,
        before,
        numbers=_capture_numbers(state, image, grid, fields, key) if offer["kind"] != "sum" else None,
        table=SameTable.prepare(grid) if offer["kind"] != "sum" else None,
        index=field_index.capture(signature, _headers(grid), state, _reading, fields[key]["row"])
        if offer["kind"] != "sum" and grid
        else None,
        unchanged=unchanged,
    )
    if proof.table and image is not None:
        proof.rescan = Rescan.prepare(proof, state, image, grid, speech, (fields[key]["row"], fields[key]["col"]))
    return proof
