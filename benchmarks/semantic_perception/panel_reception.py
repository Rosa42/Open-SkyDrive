"""Isolated, same-epoch, post-write panel identity proof. No action or verification."""

from __future__ import annotations

from math import isfinite
from types import SimpleNamespace
from weakref import ref

from freefall.perception.table_grid import analyze_table

if __package__:
    from .field_pause import _digest, _identity, _sample
    from .field_readback import _layout
    from .field_recovery import _observed, _signature
else:
    from field_pause import _digest, _identity, _sample
    from field_readback import _layout
    from field_recovery import _observed, _signature


def _compatible(anchors, rows):
    """Positive contradictions invalidate the strip. Missing text alone never refreshes."""
    found = set()
    for obj in rows:
        if not obj.get("text"):
            continue
        x, y, r, b = obj["box"]
        if not (x < r and y < b and all(isfinite(i) for i in (x, y, r, b))):
            return False
        for name, (l, t, u, v) in anchors:
            # Same padding limits as the current grid reader, solely for header sites.
            area = max(0, min(r, u) - max(x, l)) * max(0, min(b, v) - max(y, t))
            if area < 0.22 * (r - x) * (b - y):
                continue
            if (
                area < 0.78 * (r - x) * (b - y)
                or name in found
                or obj["text"].casefold() != name
                or obj.get("status", "observed") not in ("observed", "tracked")
            ):
                return False
            found.add(name)
    return True


def _clock(state):
    return tuple(state[k] for k in ("stream", "epoch", "seq", "ms", "width", "height"))


class Reception:
    """Arm immediately after receipt. Call once per missing frame, before the existing timeout."""

    @classmethod
    def start(cls, owner):
        proof = owner.dispatched
        panel = owner.panel
        if (
            not proof
            or not panel
            or not panel.signature
            or panel.signature != proof.signature
            or (panel.epoch, panel.seq, panel.ms, panel.identity) != (proof.epoch, proof.seq, proof.ms, proof.identity)
            or not owner.anchors
            or owner.fingerprint != panel.fingerprint
            or owner.last_grid != proof.ms
            or proof.token not in owner.sent
            or proof.token in owner.verified
            or len(proof.token) != 5
            or owner.written.get(proof.token[1:3]) != proof.token
            or not proof.table
            or proof.table.box != panel.box
        ):
            return None
        return cls(owner, proof, panel)

    def __init__(self, owner, proof, panel):
        self.owner = ref(owner)
        self.get_fields, self.same_panel, self.anchors_of = owner._panel_checks
        self.staged = None
        self.panel = panel
        self.token = proof.token
        self.expected = proof.expected.copy()
        self.anchors = owner.anchors
        self.version = owner.version
        self.last = panel.seq, panel.ms
        self.clocks = {}
        self.digest = None
        self.layout = None
        self.source = panel.seq
        self.closed = False

    def stage(self, state, sample, accepted, raw):
        # Do not retain the sample image, a controller, a decision, or an OCR future.
        if self.closed or self.staged is not None:
            self.closed = True
            self.staged = None
            return
        stamp = SimpleNamespace(
            stream=sample.stream,
            epoch=sample.epoch,
            seq=sample.seq,
            ms=sample.ms,
            shape=sample.image.shape,
            digest=_digest(sample.image, self.panel.box),
        )
        self.staged = (_clock(state), stamp, accepted, raw)

    def take(self, state):
        packet, self.staged = self.staged, None
        if packet is None:
            return None
        if packet[0] != _clock(state):
            self.closed = True
            return None
        return packet[1:]

    def step(self, owner, image, state, speech, grid, measurement, delivery):
        if self.closed:
            return False
        self.closed = True
        try:
            return self._step(owner, image, state, speech, grid, measurement, delivery)
        except (TypeError, KeyError, ValueError, IndexError, AttributeError, OverflowError):
            return False

    def _step(self, o, image, state, speech, grid, measurement, delivery):
        p = self.panel
        q, ms = state["seq"], state["ms"]
        last, prev = self.last
        layout = _layout(grid)
        if (
            o is not self.owner()
            or o.version != self.version
            or p.fingerprint != o.fingerprint
            or o.anchors != self.anchors
            or self.token not in o.sent
            or self.token in o.verified
            or o.written.get(self.token[1:3]) != self.token
            or o.committed
            or o.recovery
            or o.paused_panel
            or o.pending
            or o.unresolved
            or o.overflow
            or o.last_grid is None
            or not 0 <= prev - o.last_grid <= 900
            or q != last + 1
            or not 0 < ms - prev <= 250
            or not 0 < ms - p.ms <= 2400
            or len(self.clocks) >= 32
            or state.get("reset")
            or state["phase"] == "baseline"
            or state["epoch"] != p.epoch
            or _identity(state, speech) != p.identity
            or image.shape[:2] != (state["height"], state["width"])
            or not layout
            or layout[0] != p.box
            or self.layout
            and self.layout != layout
            or any((grid.get("source") or {}).get(k) != state[k] for k in ("seq", "ms", "stream", "epoch"))
            or tuple(tuple(c["box"]) for c in grid["cells"]) != tuple(r[0] for r in p.register)
            or not _compatible(self.anchors, state["objects"])
        ):
            return False
        current = _digest(image, p.box)
        if current is None or (self.digest and self.digest != current):
            return False
        self.digest = current
        self.layout = layout
        self.last = q, ms
        self.clocks[q] = ms
        if not delivery:
            self.closed = ms - o.last_grid > 900
            return False
        sample, accepted, raw = delivery
        if (
            not self.source < sample.seq < q
            or self.clocks.get(sample.seq) != sample.ms
            or not 0 < sample.ms - o.last_grid <= 900
            or not 0 < ms - sample.ms <= 900
            or (sample.stream, sample.epoch) != (state["stream"], state["epoch"])
            or sample.shape != image.shape
            or sample.digest != current
            or not _compatible(self.anchors, raw)
            or not _compatible(self.anchors, accepted)
        ):
            return False
        self.source = sample.seq
        if not self.same_panel(self.anchors, accepted) or not self.same_panel(self.anchors, raw):
            # A missing header may wait only within the original clock.
            self.closed = ms - o.last_grid > 900
            return False
        incoming = p.delivery(state, sample, accepted, raw)
        if not incoming or measurement is None:
            return False
        if not self._confirm(image, incoming, grid, measurement, raw, sample):
            return False
        # Identity only. Never grant verification, permission, a proposal, or a current target.
        o.last_grid = sample.ms
        o.version += 1
        self.version = o.version
        o.preview = o.previous = o.early_copy = None
        o._copy_start = o._copy_first = None
        o.prior_values = {}
        self.closed = False
        return True

    def _confirm(self, image, incoming, grid, measurement, raw, sample):
        tab = analyze_table(image, incoming, measurement=measurement)
        fields = self.get_fields(tab)
        return bool(
            _layout(tab) == self.layout
            and self.anchors_of(tab, *self.panel.fingerprint) == self.anchors
            and _sample(incoming, tab, fields, self.panel.fingerprint) == (sample.seq, sample.ms)
            and _signature(fields) == self.panel.signature
            and _observed(fields) == self.expected
            and all(
                not c["ambiguous"] and c["ink"] == bool(c["text"]) and len(c["text_ids"]) == int(bool(c["text"]))
                for c in tab["cells"]
            )
        )
