"""One causal, constant-velocity forecast for an already associated region.

No matching, inputs or authorization here. Coordinates are source pixels, time
is monotonic milliseconds. Only compare a forecast with an independent later
observation of the same region. A forecast is never a substitute measurement.
"""

from __future__ import annotations

from dataclasses import dataclass
import math


@dataclass(frozen=True)
class Sample:
    scope: tuple
    seq: int
    ms: float
    box: tuple[int, int, int, int]
    support: int

    @property
    def center(self):
        x, y, u, v = self.box
        return ((x + u) / 2, (y + v) / 2)

    def valid(self):
        return (
            isinstance(self.scope, tuple)
            and bool(self.scope)
            and all((type(s) is int and s >= 0) or (type(s) is str and s) for s in self.scope)
            and type(self.seq) is int
            and self.seq >= 0
            and type(self.ms) in (int, float)
            and math.isfinite(self.ms)
            and self.ms >= 0
            and type(self.support) is int
            and self.support >= 3
            and type(self.box) is tuple
            and len(self.box) == 4
            and all(type(x) is int for x in self.box)
            and 0 <= self.box[0] < self.box[2]
            and 0 <= self.box[1] < self.box[3]
        )

    def follows(self, old):
        return (
            self.valid()
            and old is not None
            and old.valid()
            and self.scope == old.scope
            and self.seq == old.seq + 1
            and 0 < self.ms - old.ms <= 250
            and all(self.box[i + 2] - self.box[i] == old.box[i + 2] - old.box[i] for i in (0, 1))
        )


@dataclass(frozen=True)
class Forecast:
    sample: Sample
    velocity: tuple[float, float]
    history_velocity: tuple[float, float]

    @property
    def seq(self):
        return self.sample.seq

    def at(self, ms, *, history=False):
        dt = ms - self.sample.ms
        if not 0 < dt <= 250:
            return None
        v = self.history_velocity if history else self.velocity
        return tuple(x + s * dt for x, s in zip(self.sample.center, v, strict=True))


class Trajectory:
    """Use only the last two (three for smoothed velocity) measured centers."""

    def __init__(self):
        self.previous = self.last = None

    def observe(self, current):
        recent, earlier = self.last, self.previous
        if not current.follows(recent):
            self.previous = None
            self.last = (
                current
                if current.valid()
                and (
                    recent is None
                    or recent.scope != current.scope
                    or current.seq > recent.seq
                    and current.ms > recent.ms
                )
                else None
            )
            return None
        self.previous, self.last = recent, current

        def velocity(origin):
            dt = current.ms - origin.ms
            return tuple((x - y) / dt for x, y in zip(current.center, origin.center, strict=True))

        return Forecast(current, velocity(recent), velocity(earlier or recent))
