"""Local, single-instruction pointer for picking a previously indicated moving object.

Only the Brain owns dispatch. No application, evaluator, cursor or input device
is available to the observer. Each instance belongs to exactly one task.
"""

from __future__ import annotations

import asyncio
from collections import Counter
from dataclasses import dataclass, field
from threading import Event
from uuid import uuid4

from ..commands import quote
from ..perception.referent import Reference, select
from .bound import BoundClick
from .dexter import PointResult


@dataclass
class SelectionReport:
    status: str = "unverified"
    pointer_status: str = ""
    actions: list[dict] = field(default_factory=list)
    counts: Counter = field(default_factory=Counter)
    captures: dict = field(default_factory=dict)


class SelectionPlan:
    """Issue the grounded selection clause once. Model output cannot supply command lines."""

    name = "local:tracked-selection"
    supports_images = False
    supports_audio_in = False

    def __init__(self, plan):
        self.text = plan["selection"]
        self.sent = False

    async def stream(self, messages, *, images=(), tools=(), max_tokens=800):
        if self.sent:
            return
        self.sent = True
        yield "point " + quote(self.text) + "\n"


class Observer:
    """Run geometry in order, retaining at most one pending OCR result."""

    def __init__(self, plan, counts):
        from ..perception.regions_fast import discover
        from ..perception.semantic import SemanticStream

        self.stream = SemanticStream(uuid4().hex, max_gap_ms=250, detector=discover)
        self.reference = Reference(plan, self._track)
        self.counts = counts
        self.source = None
        self.seq = 0

    def _track(self, **info):
        if info["cue"]:
            self.counts["cue_frames"] += 1
        if info["armed"]:
            self.counts["armed_frames"] += 1
        if info["relation"]:
            self.counts["relation_frames"] += 1

    def step(self, frame, sample, rows, request):
        import cv2 as cv
        import numpy as np

        image = cv.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame.height, frame.width):
            raise ValueError("invalid source image")
        d = frame.display
        source = (d.display_id, d.x, d.y, d.width_pt, d.height_pt, d.scale, frame.width, frame.height)
        if self.source is not None and source != self.source:
            raise ValueError("display changed")
        self.source = source
        if frame.seq <= self.seq:
            raise ValueError("frame rollback")
        self.seq = frame.seq
        state = self.stream.feed(image, frame.t * 1000, seq=frame.seq)
        self.counts["frames"] += 1
        if state["reset"]:
            self.counts["reset_" + state["reset"]] += 1
        if sample is not None:
            self.counts["ocr_accepted"] += self.stream.annotate(sample, rows, kind="text")
        candidate = self.reference.observe(image, state)
        return state, candidate, self.stream.sample(image) if request else None


class TrackedPointer:
    name = "local:tracked-selection"

    def __init__(self, plan, reader, selector, *, max_clicks, max_seconds, fps, report):
        self.plan = plan
        self.reader = reader
        self.selector = selector
        self.max_clicks = max_clicks
        self.max_seconds = max_seconds
        self.report = report
        # Leave room for the Executor's pre-press hover and normal queue latency.
        # This can only shorten the proposal window. The actual send rechecks it.
        self.propose_by = 0.075
        self._selecting = Event()
        self.started = False
        self.pending = None

    def min_interval(self):
        """Only slow capture while a stable candidate awaits selection."""
        return 0.16 if self._selecting.is_set() else 0

    def current(self):
        """Final recheck for a backend with an additional event queue."""
        pending = self.pending
        if pending is None:
            return False
        click, frames, stopped, deadline = pending
        now = self.clock.now()
        return not stopped() and now < deadline and click.current(frames.newest(), now)

    async def point(self, instruction, *, frames, dispatch, should_stop, stop_after_press=False):
        if self.started or instruction != self.plan["selection"]:
            return PointResult("impossible", "no matching unused plan")
        self.started = True
        counts = self.report.counts
        obs = Observer(self.plan, counts)
        result = PointResult("timeout")
        deadline = min(self.deadline, self.clock.now() + self.max_seconds)
        ocr = sample = choice = key = answer = None
        authorized = None
        try:
            while self.clock.now() < deadline:
                if should_stop():
                    result.status = "stopped"
                    break
                frame = await frames.wait_for(lambda f: f.seq > obs.seq, timeout=0.1)
                if frame is None:
                    continue
                rows = None
                if ocr is not None and ocr.done():
                    rows, ocr = ocr.result(), None
                    counts["ocr_reads"] += 1
                state, candidate, new = await asyncio.to_thread(
                    obs.step, frame, sample if rows is not None else None, rows, ocr is None
                )
                result.steps += 1
                if new is not None:
                    sample = new
                    ocr = asyncio.create_task(asyncio.to_thread(self.reader, new.image))
                if choice is not None and choice.done():
                    answer, choice = choice.result(), None
                    result.inference_ms.append(answer["sonic_ms"])
                    counts["decisions"] += 1
                    if key is None:
                        answer = None
                if state["reset"] or not candidate:
                    self._selecting.clear()
                    authorized = None
                    continue
                token = candidate["token"], candidate["prompt"]
                if authorized != token:
                    self._selecting.set()
                    stable_since = self.clock.now()
                    authorized = token
                    answer = None
                    key = None
                if answer is None and choice is None:
                    key = token
                    choice = asyncio.create_task(asyncio.to_thread(select, self.selector, self.plan, token[1]))
                    continue
                if key != token or not answer or answer["selection"] != "select" or answer["review"] is not False:
                    continue
                now = self.clock.now()
                if now >= deadline or should_stop():
                    break
                if (
                    frames.newest() is not frame
                    or frame.t <= stable_since
                    or now - frame.t > self.propose_by
                    or not obs.stream.change.current(state, now * 1000)
                ):
                    counts["late"] += 1
                    continue
                l, t, r, b = candidate["box"]
                click = BoundClick(frame, int((l + r) // 2), int((t + b) // 2))
                # Consume the observation before giving up control, even on failure.
                obs.reference.consumed = candidate["token"]
                counts["proposals"] += 1
                self.pending = (click, frames, should_stop, deadline)
                try:
                    ok = await dispatch(click)
                finally:
                    self.pending = None
                    self._selecting.clear()
                if not ok:
                    result.status = "stopped"
                    result.detail = "no confirmed dispatch"
                    break
                result.lines.append(f"click {click.x} {click.y}")
                counts["pressed"] += 1
                if stop_after_press or counts["pressed"] >= self.max_clicks:
                    result.status = "pressed"
                    break
        finally:
            self._selecting.clear()
            # No buffered image, proposal, or model job is carried into another task.
            jobs = [job for job in (ocr, choice) if job is not None]
            for job in jobs:
                job.cancel()
            await asyncio.gather(*jobs, return_exceptions=True)
        self.report.pointer_status = result.status
        return result
