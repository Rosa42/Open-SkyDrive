"""Bounded re-identification of a stationary, fully labeled form after OCR loss.

The pixel digest can veto continuity but cannot attest to field identity. Two
independent new readings must also reproduce the complete spatial register.
No pointer target, model choice or image is retained.
"""

from dataclasses import dataclass
from hashlib import sha256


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


def _sample(state, grid, fields, fingerprint):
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
                or not (0 <= ms <= state["ms"] <= ms + 1200)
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

    def unchanged(self, image, state, speech):
        return (
            self.identity == _identity(state, speech)
            and image is not None
            and image.shape[:2] == (state["height"], state["width"])
            and state["seq"] > self.seq
            and 0 < state["ms"] - self.ms <= 2400
            and _digest(image, self.box) == self.digest
        )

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
        if grid.get("box") and tuple(grid["box"]) != self.box:
            return "stale"
        if grid.get("cells") and grid.get("header_cols"):
            # Missing crops can wait. A positive contradiction cannot be
            # erased by a later reappearance of the old contents.
            old = {box: text for box, text, _, _ in self.register}
            if any(text and box in old and old[box] != text for box, text, _, _ in _register(grid)):
                return "stale"
        stamp = _sample(state, grid, fields, self.fingerprint)
        if not stamp or not (self.seq < stamp[0] and self.ms < stamp[1]):
            self.first = None
            return "wait"
        if _register(grid) != self.register:
            return "stale"
        if self.first and stamp[0] > self.first[0] and stamp[1] > self.first[1]:
            return "verified"
        if self.first and stamp != self.first:
            return "stale"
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
        _identity(state, speech), state["epoch"], state["seq"], state["ms"], box, digest, _register(grid), fingerprint
    )
