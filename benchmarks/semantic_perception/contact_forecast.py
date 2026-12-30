"""One-step forecast diagnostics. Only unordered counts and distances leave this module.

Input is the same CrossingStream packet the foreground controller just obtained.
A successful comparison checks consistency with that tracker, not actual arrival.
"""

from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
from math import dist, isfinite


def _center(box):
    return ((box[0] + box[2]) / 2, (box[1] + box[3]) / 2)


def _measure(histogram, value):
    # Round to the nearest ms and bound the number of bins, even for late data.
    histogram[min(1001, max(-1001, round(value)))] += 1


def _quantiles(histogram):
    n = histogram.total()
    out = dict(n=n, clipped=histogram[-1001] + histogram[1001])
    seen = 0
    for value in sorted(histogram):
        seen += histogram[value]
        for rank in (50, 95):
            if 100 * seen >= rank * n:
                out.setdefault(f"p{rank}", value)
    return out


def _identity(row):
    if isinstance(row, dict) and type(row.get("track_id")) is int and type(row.get("target_id")) is int:
        return row["track_id"], row["target_id"]
    return None


@dataclass(frozen=True, slots=True, repr=False)
class _Origin:
    scope: tuple
    seq: int
    capture: float
    available: float
    upper: float
    track: int
    target: int
    text: str
    outline: tuple
    xy: tuple
    velocity: tuple
    transition: bool


def _ground(data, origin):
    # Never assume that a reused ID still has the same label or that this
    # label occurs just once. This private comparison never logs either.
    sites = [s for s in data["targets"] if s["id"] == origin.target or s["text"].casefold() == origin.text.casefold()]
    if len(sites) != 1 or sites[0]["id"] != origin.target or sites[0]["text"] != origin.text:
        return None, "identity"
    if sites[0]["source"] != "outline" or tuple(sites[0]["box"]) != origin.outline:
        return None, "outline"
    tracks = [t for t in data["tracks"] if t["id"] == origin.track]
    if len(tracks) != 1:
        return None, "track"
    return tracks[0], None


def _problem(data, state, available):
    if data["reset"] or state.get("reset") or state.get("phase") == "baseline":
        return "reset"
    if not data.get("stream") or any(
        k not in data or data[k] != state.get(k) for k in ("stream", "epoch", "seq", "ms")
    ):
        return "break"
    ms, expires = data["ms"], state["expires_ms"]
    if not all(map(isfinite, (ms, expires, available))) or min(available, expires) < ms:
        return "clock"
    if available > expires:
        return "expired"
    # Retain the study's independent 100 ms budget. The live controller's
    # frame expiry may be different and is never changed by this observer.
    if available - ms > 100:
        return "past_budget"
    return None


class ContactForecast:
    """Hold at most one packet of forecast state and no trajectory history."""

    def __init__(self):
        self.pending = []
        self.totals = Counter(
            frames=0,
            prediction_frames=0,
            empty_event_frames=0,
            predictions=0,
            transitions=0,
            usable=0,
            checked=0,
            transition_checked=0,
            within3=0,
            transition3=0,
            hold3=0,
        )
        self.rejected, self.next_rejected = Counter(), Counter()
        self.age, self.lead, self.width = Counter(), Counter(), Counter()
        self.error = self.hold = 0.0

    def observe(self, data, state, available):
        prior, self.pending = self.pending, []
        rows = data.get("predictions", ())
        t = self.totals
        t["frames"] += 1
        if not rows and not prior:
            return
        t["prediction_frames"] += bool(rows)
        t["empty_event_frames"] += bool(rows) and not data["events"]
        t["predictions"] += len(rows)
        if len(rows) > 16 or len(data["events"]) > 128 or len(data["tracks"]) > 48 or len(data["targets"]) > 48:
            # Don't cherry-pick a subset when the packet exceeds the work limit.
            if rows:
                self.rejected["overflow"] += len(rows)
            if prior:
                self.next_rejected["overflow"] += len(prior)
            return
        issue = _problem(data, state, available)
        for old in prior:
            reason = issue or self._check(data, available, old)
            if reason:
                self.next_rejected[reason] += 1
        if not rows:
            return
        changes = {_identity(e) for e in data["events"] if e.get("kind") == "approaching"}
        keys = Counter(map(_identity, rows))
        for p in rows:
            key = _identity(p)
            transition = key is not None and key in changes
            t["transitions"] += transition
            reason = issue
            if issue not in ("clock", "reset", "break"):
                _measure(self.age, available - data["ms"])
                if key is None:
                    reason = issue or "invalid"
                elif keys[key] != 1:
                    reason = issue or "duplicate"
                else:
                    reason = self._read(data, available, p, transition, issue)
            if reason:
                self.rejected[reason] += 1
            else:
                t["usable"] += 1

    def _read(self, data, available, p, transition, issue):
        window = p.get("window_ms", ())
        if (
            p.get("kind") != "approaching"
            or p.get("ms") != data["ms"]
            or not isinstance(p.get("text"), str)
            or not isinstance(window, (tuple, list))
            or len(window) != 2
            or not all(type(v) in (int, float) and isfinite(v) for v in window)
            or window[0] > window[1]
            or any(
                not isinstance(p.get(k), (tuple, list))
                or len(p[k]) != n
                or not all(type(v) in (int, float) and isfinite(v) for v in p[k])
                for k, n in (("box", 4), ("target_box", 4), ("velocity", 2))
            )
        ):
            return issue or "invalid"
        low, high = window
        _measure(self.lead, low - available)
        _measure(self.width, high - low)
        if issue:
            return issue
        if low <= available:
            return "late_window"
        origin = _Origin(
            (data["stream"], data["epoch"]),
            data["seq"],
            data["ms"],
            available,
            high,
            p["track_id"],
            p["target_id"],
            p["text"],
            tuple(p["target_box"]),
            _center(p["box"]),
            tuple(p["velocity"]),
            transition,
        )
        track, reason = _ground(data, origin)
        if reason:
            return reason
        if (
            track["box"] != p["box"]
            or tuple(track["velocity"]) != origin.velocity
            or not all(map(isfinite, origin.velocity))
        ):
            return "track"
        self.pending.append(origin)
        return None

    def _check(self, data, available, old):
        if (data["stream"], data["epoch"]) != old.scope or data["seq"] != old.seq + 1:
            return "break"
        ms = data["ms"]
        if ms <= old.capture or available < old.available:
            return "clock"
        if ms < old.available:
            return "before_read"
        if ms > old.upper or ms > old.capture + 180:
            return "outside_window"
        if available > old.capture + 180:
            return "late_delivery"
        track, reason = _ground(data, old)
        if reason:
            return reason
        # Project only to the immediately following *capture* time. A
        # changed direction can yield a large error and must still count.
        dt = (ms - old.capture) / 1000
        projected = tuple(x + dt * v for x, v in zip(old.xy, old.velocity, strict=True))
        measured = _center(track["box"])
        error, baseline = dist(projected, measured), dist(old.xy, measured)
        self.error += error
        self.hold += baseline
        self.totals["checked"] += 1
        self.totals["transition_checked"] += old.transition
        self.totals["within3"] += error <= 3
        self.totals["transition3"] += old.transition and error <= 3
        self.totals["hold3"] += baseline <= 3
        return None

    def finish(self):
        if self.pending:
            self.next_rejected["censored"] += len(self.pending)
            self.pending.clear()
        n = self.totals["checked"]
        return dict(
            self.totals,
            rejected=dict(self.rejected),
            next_rejected=dict(self.next_rejected),
            age_ms=_quantiles(self.age),
            lead_ms=_quantiles(self.lead),
            width_ms=_quantiles(self.width),
            mean_error_px=round(self.error / n, 3) if n else None,
            mean_hold_px=round(self.hold / n, 3) if n else None,
        )
