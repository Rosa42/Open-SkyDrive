"""One single-writer stream per visual region. Emits evidence, never executable commands."""

from __future__ import annotations

import math
from collections import deque

import cv2 as cv
import numpy as np

from .visual_change import Changes, _boxes, _mask, _motion, _validate


class ChangeStream:
    """Capture times must share one monotonic clock with the consumer. XYXY boxes use source pixels."""

    def __init__(
        self, stream_id, *, roi=(0, 0, 1, 1), threshold=12, max_gap_ms=120, quiet_ms=120, ttl_ms=150, motion=True
    ):
        x, y, r, b = roi
        if not isinstance(stream_id, str) or not stream_id or not (0 <= x < r <= 1 and 0 <= y < b <= 1):
            raise ValueError("require a stream name and a normalized XYXY region")
        if not all(math.isfinite(v) and v > 0 for v in (quiet_ms, ttl_ms)):
            raise ValueError("quiet and expiry times must be positive and finite")
        self.stream_id = stream_id
        self.roi = tuple(roi)
        self.quiet = quiet_ms
        self.ttl = ttl_ms
        self.motion = motion
        self.sensor = Changes(threshold, max_gap_ms)
        self.seq = None
        self.ms = None
        self.shape = None
        self.epoch = 0
        self.revision = 0
        self._flow = deque(maxlen=5)

    def current(self, packet, now_ms):
        """Check only visual freshness. This does not grant authority to act."""
        return (
            self.ms is not None
            and math.isfinite(now_ms)
            and self.ms <= now_ms <= self.ms + self.ttl
            and packet.get("stream") == self.stream_id
            and packet.get("epoch") == self.epoch
            and packet.get("seq") == self.seq
            and packet.get("ms") == self.ms
            and packet.get("phase") != "baseline"
        )

    def from_frame(self, frame):
        """Adapter for freefall.types.Frame after FrameRing assigns a sequence number."""
        if not frame.jpeg:
            raise ValueError("missing frame JPEG")
        image = cv.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame.height, frame.width):
            raise ValueError("frame dimensions do not match JPEG")
        return self.feed(image, frame.t * 1000, seq=frame.seq)

    def _velocity(self, ms, thumb, rect):
        while self._flow and ms - self._flow[0][0] > max(90, self.sensor.max_gap_ms):
            self._flow.popleft()
        velocity = None
        if self.motion and self._flow:
            t, old = min(self._flow, key=lambda item: abs(ms - item[0] - 55))
            changed = _mask(old, thumb, self.sensor.threshold)
            if changed.any() and changed.mean() < 0.70:
                velocity = _motion(old, thumb, changed, rect, ms - t)
        self._flow.append((ms, thumb))
        return velocity

    def _reversed(self, velocity, ms):
        # A moving object often slows down to a short standstill before reversing.
        # Keep its previous direction briefly, but never across a discontinuity.
        if self._direction and ms - self._direction_ms > 750:
            self._direction = None
            self._votes = 0
        if not velocity:
            self._votes = 0
            return False
        vx, vy = velocity["vx"], velocity["vy"]
        length = math.hypot(vx, vy)
        if length < 1:
            return False
        direction = (vx / length, vy / length)
        old = self._direction
        self._direction_ms = ms
        if old and direction[0] * old[0] + direction[1] * old[1] < -0.65:
            self._votes += 1
            if self._votes < 2:
                return False
            self._direction = direction
            self._votes = 0
            return True
        self._direction = direction
        self._votes = 0
        return False

    def feed(self, bgr, ms, *, seq=None):
        ms = float(ms)
        _validate(bgr, ms)
        if seq is None:
            seq = 0 if self.seq is None else self.seq + 1
        if type(seq) is not int or seq < 0 or (self.seq is not None and (seq <= self.seq or ms <= self.ms)):
            raise ValueError("sequence and time must both increase")
        h, w = bgr.shape[:2]
        x, y, r, b = self.roi
        rect = (int(x * w), int(y * h), math.ceil(r * w), math.ceil(b * h))
        l, t, right, bottom = rect
        reason = None
        if self.seq is None:
            reason = "initial"
        elif self.shape != bgr.shape:
            reason = "resize"
        elif seq != self.seq + 1:
            reason = "missing_frame"
        elif ms - self.ms > self.sensor.max_gap_ms:
            reason = "time_gap"
        if reason:
            self.sensor = Changes(self.sensor.threshold, self.sensor.max_gap_ms)
            self._flow.clear()
            self.epoch += 1
            self._active = False
            self._direction = None
            self._votes = 0
        reading = self.sensor.feed(bgr[t:bottom, l:right], ms)
        thumb = self.sensor.history[-1][1]
        velocity = self._velocity(ms, thumb, rect)

        def offset(boxes):
            return [[a + l, c + t, d + l, e + t] for a, c, d, e in boxes]

        recent = offset(reading["recent"])
        middle = offset(reading["middle_only"])
        events = []

        def emit(kind, start, peak, areas):
            self.revision += 1
            events.append(dict(id=self.revision, kind=kind, before=start, peak=peak, observed=seq, boxes=areas))

        if reason:
            self._anchor = thumb
            self._anchor_seq = seq
            if reason != "initial":
                emit("discontinuity", self.seq, None, [])
            phase = "baseline"
        else:
            cumulative = _mask(self._anchor, thumb, self.sensor.threshold)
            if not self._active and cumulative.any():
                self._active = True
                self._peak_count = 0
                self._last_change = ms
                self._still = thumb
                emit("started", self._anchor_seq, seq, _boxes(cumulative, rect))
            turn = self._reversed(velocity, ms)
            if turn:
                emit(
                    "reversed",
                    self._anchor_seq,
                    self._peak if self._active and self._peak_count else seq,
                    recent or _boxes(cumulative, rect),
                )
            if self._active:
                count = int(cumulative.sum())
                if count > self._peak_count:
                    self._peak_count = count
                    self._peak = seq
                    self._peak_boxes = _boxes(cumulative, rect)
                if recent or _mask(self._still, thumb, self.sensor.threshold).any():
                    self._last_change = ms
                    self._still = thumb
                if ms - self._last_change >= self.quiet:
                    kind = "settled" if count else "returned"
                    emit(kind, self._anchor_seq, self._peak, _boxes(cumulative, rect) if count else self._peak_boxes)
                    self._active = False
                    self._anchor = thumb
                    self._anchor_seq = seq
            phase = "changing" if self._active else "quiet"

        self.seq, self.ms, self.shape = seq, ms, bgr.shape
        hint = "observe" if reason else "inspect" if events else "track" if self._active else "idle"
        return dict(
            schema="visual-change/1",
            stream=self.stream_id,
            epoch=self.epoch,
            seq=seq,
            ms=ms,
            expires_ms=ms + self.ttl,
            roi=list(rect),
            phase=phase,
            reset=reason,
            revision=self.revision,
            hint=hint,
            recent=recent,
            middle_only=middle,
            middle_ms=reading["middle_ms"],
            motion=velocity,
            events=events,
        )
