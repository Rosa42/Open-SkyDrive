"""One local pointer proposal. Neither a wire command nor permission to act."""

from __future__ import annotations

from dataclasses import dataclass, field
from math import isfinite
from threading import Lock

from ..types import Frame


def _geometry(frame: Frame) -> tuple:
    d = frame.display
    if d is None:
        return ()
    return d.display_id, d.x, d.y, d.width_pt, d.height_pt, d.scale, d.is_main


@dataclass(frozen=True, slots=True, eq=False)
class BoundClick:
    """Anchor one left click to the original pixels and session clock, including across awaits."""

    frame: Frame = field(repr=False)
    x: int
    y: int
    seq: int = field(init=False)
    t: float = field(init=False)
    width: int = field(init=False)
    height: int = field(init=False)
    _display: tuple = field(init=False, repr=False)
    _jpeg: bytes = field(init=False, repr=False)
    _used: Lock = field(init=False, default_factory=Lock, repr=False)

    def __post_init__(self) -> None:
        f = self.frame
        if (
            not isinstance(f, Frame)
            or type(f.jpeg) is not bytes
            or not f.jpeg
            or type(f.t) not in (int, float)
            or not isfinite(f.t)
            or f.t < 0
            or any(type(n) is not int for n in (f.seq, f.width, f.height, self.x, self.y))
            or f.seq <= 0
            or not 0 <= self.x < f.width
            or not 0 <= self.y < f.height
        ):
            raise ValueError("invalid local pointer observation")
        object.__setattr__(self, "seq", f.seq)
        object.__setattr__(self, "t", f.t)
        object.__setattr__(self, "width", f.width)
        object.__setattr__(self, "height", f.height)
        object.__setattr__(self, "_display", _geometry(f))
        object.__setattr__(self, "_jpeg", f.jpeg)

    def claim(self) -> bool:
        """Consume even a denied proposal. Never wait behind another dispatch."""
        return self._used.acquire(blocking=False)

    def current(self, newest: Frame | None, now: float) -> bool:
        # Capturer may update meta["verified_t"] while retaining old pixels.
        return (
            newest is self.frame
            and self.t <= now <= self.t + 0.150
            and self.seq == newest.seq
            and self.t == newest.t
            and self.width == newest.width
            and self.height == newest.height
            and self._jpeg is newest.jpeg
            and self._display == _geometry(newest)
        )
