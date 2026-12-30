"""Bounded, in-session diagnostics for an already chosen discrete operation.

The caller verifies group identity, the actual receipt and the isolated
readback. A previous association estimates an observation, never causality.
"""

from __future__ import annotations

from collections import Counter, deque
from dataclasses import dataclass
from math import isfinite


def _distance(a, b):
    return max(abs(x - y) for x, y in zip(a, b, strict=True))


@dataclass(frozen=True, slots=True)
class _Frozen:
    key: tuple
    capture: float
    ready: float
    before: tuple
    expected: tuple | None
    support: int


class DiscreteEffect:
    """One action kind, one group, one receipt outstanding. No input or action API."""

    def __init__(self, radius):
        if not isfinite(radius) or radius < 0:
            raise ValueError("invalid feature tolerance")
        self.radius = radius
        self.history = deque(maxlen=24)
        self.counts, self.unknown = Counter(), Counter()
        self.errors = {"single": Counter(), "supported": Counter()}
        self.age = self.gap = 0.0
        self.scope = self.blocked = self.preview = self.pending = None

    def interrupt(self, reason):
        if self.scope is not None:
            self.unknown[reason] += 1
            self.counts["lost_readback"] += int(self.pending is not None)
        self.scope = self.preview = self.pending = None
        self.history.clear()
        return False

    def begin(self, scope, seq, ms, expires, available):
        self.preview = None
        if not scope or not all(map(isfinite, (ms, expires, available))) or not ms <= available <= expires:
            return self.interrupt("stale_frame")
        if self.scope is not None and (
            self.scope != scope or self.seq + 1 != seq or not 0 < ms - self.ms <= 250 or available < self.available
        ):
            return self.interrupt("continuity")
        if self.pending and (ms <= self.received or available - self.pending.capture > 1200):
            return self.interrupt("readback_clock")
        if scope == self.blocked:
            return False
        self.scope, self.seq, self.ms, self.expires, self.available = scope, seq, ms, expires, available
        return True

    def freeze(self, member, before, clock):
        """Freeze before delivery. A lone observation is only an internal baseline."""
        if self.scope is None or self.pending or self.preview:
            return None
        before = tuple(before)
        if (
            not before
            or len(before) > 32
            or not all(map(isfinite, before))
            or (self.history and len(before) != len(self.history[-1][0]))
        ):
            self.interrupt("feature")
            return None
        hits = [b for a, b in self.history if _distance(a, before) <= self.radius]
        # A single query can bridge two previously unrelated feature clusters.
        if hits and (
            any(max(dim) - min(dim) > self.radius for dim in zip(*hits, strict=True))
            or any(_distance(h, before) <= self.radius for h in hits)
        ):
            self.blocked = self.scope
            self.interrupt("ambiguous")
            return None
        value = hits[-1] if hits else None
        ready = clock()
        if not self.available <= ready <= self.expires:
            self.interrupt("late_query")
            return None
        self.preview = _Frozen((self.seq, member), self.ms, ready, before, value, len(hits))
        self.counts["frozen"] += 1
        return value if len(hits) >= 2 else None

    def accept(self, key, received):
        frozen, self.preview = self.preview, None
        if self.pending or not frozen or key != frozen.key:
            return self.interrupt("receipt")
        if not frozen.ready <= received <= self.expires:
            return self.interrupt("receipt_clock")
        self.pending, self.received = frozen, received
        self.counts["sent"] += 1
        tier = "cold" if not frozen.support else "single" if frozen.support == 1 else "supported"
        self.counts[tier + "_sent"] += 1
        self.age += frozen.ready - frozen.capture
        self.gap += received - frozen.ready
        return True

    def verify(self, key, after, available):
        """Only for a verified, isolated change observed on two subsequent frames."""
        p = self.pending
        if not p or key != p.key or self.seq < key[0] + 2:
            return self.interrupt("unbound")
        if not self.available <= available <= self.expires or available - p.capture > 1200:
            return self.interrupt("readback_clock")
        after = tuple(after)
        if len(after) != len(p.before) or not all(map(isfinite, after)):
            return self.interrupt("feature")
        baseline = _distance(p.before, after)
        if baseline <= self.radius:
            return self.interrupt("inconclusive")
        self.pending = None
        self.counts["verified"] += 1
        if p.expected is not None:
            score = self.errors["single" if p.support == 1 else "supported"]
            error = _distance(p.expected, after)
            score.update(n=1, within=int(error <= self.radius), error=error, hold=baseline)
            if error > self.radius:
                self.counts["conflicts"] += 1
                self.blocked = self.scope
                return self.interrupt("conflicting_effect")
        self.history.append((p.before, after))
        self.counts["learned"] += 1
        return True

    def summary(self):
        def mean(total, n):
            return round(total / n, 3) if n else None

        def scores(q):
            return dict(
                n=q["n"], within=q["within"], mean_error=mean(q["error"], q["n"]), mean_hold=mean(q["hold"], q["n"])
            )

        n = self.counts["sent"]
        return dict(
            counts=dict(self.counts),
            unknown=dict(self.unknown),
            mean_age_ms=mean(self.age, n),
            mean_receipt_gap_ms=mean(self.gap, n),
            **{k: scores(v) for k, v in self.errors.items()},
        )
