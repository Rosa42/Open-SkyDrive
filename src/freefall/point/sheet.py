"""One task-scoped, strictly bounded numeric table editor for an isolated surface.

No app or evaluator handles are exposed to the semantic observer. Screen data
can nominate a field, but cannot approve any operation or supply a command.
"""

from __future__ import annotations

import asyncio
import re
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from time import perf_counter
from uuid import uuid4

from ..perception.fields import numeric_text
from .bound import BoundClick, BoundEnter, BoundType, safe_number
from .dexter import PointResult


@dataclass(frozen=True)
class Ticket:
    proposal: BoundClick | BoundType | BoundEnter
    frames: object
    stopped: object
    deadline: float
    revision: int
    purpose: str = ""

    def valid(self, now, revision):
        return (
            not self.stopped()
            and now < self.deadline
            and revision == self.revision
            and self.proposal.current(self.frames.newest(), now)
        )

    def matches(self, cmd, verdict):
        if (
            verdict.action != "confirm"
            or verdict.force
            or verdict.backend != "local"
            or verdict.risk is None
            or not 0 <= verdict.risk <= 1
        ):
            return False
        p = self.proposal
        if not (
            verdict.reason == f"risk {verdict.risk:.2f} >= 0.6"
            or (type(p) is BoundEnter and verdict.reason == "the focused element is unknown")
        ):
            return False
        if type(p) is BoundClick:
            return cmd.verb == "click" and cmd.args == dict(x=p.x, y=p.y, button="left", count=1)
        if type(p) is BoundType:
            return cmd.verb == "type" and cmd.args == dict(text=p.text)
        return type(p) is BoundEnter and cmd.verb == "press" and cmd.args == dict(keys=["return"])


def visible_endpoint(subject, state):
    """A named activity must visibly end before submitting a batch of edits."""
    name = re.escape(subject)
    ended = re.compile(name + r"\s+(?:ended|finished|complete|completed|over)", re.I)
    active = re.compile(
        r"\b(?:(?:on|in) (?:a |the )?"
        + name
        + r"|"
        + name
        + r" (?:is )?(?:active|ongoing|pending|in progress|resumed|not))\b",
        re.I,
    )
    count = 0
    for obj in state["objects"]:
        text = obj.get("text", "").strip()
        if active.search(text):
            return False
        if ended.fullmatch(text):
            ms = obj.get("evidence", {}).get("text", {}).get("ms", -1e9)
            if obj.get("status") in ("lost", "ambiguous", "reappeared") or not 0 <= state["ms"] - ms <= 1800:
                return False
            count += 1
    return count == 1


def wait_reason(kind, has_endpoint, ended, quiet_ms):
    """Silence can defer a new edit, but can never stand in for a submission cue."""
    if kind == "finish" and not (has_endpoint and ended):
        return "await_endpoint"
    if quiet_ms is None or not isfinite(quiet_ms) or quiet_ms < 2100:
        return "listening"
    if has_endpoint and not ended and quiet_ms < 4000:
        return "await_quiet"
    return None


@dataclass
class Readback:
    consecutive: int = 0

    def observe(self, full, crop):
        # A missing reading is neutral. An explicit disagreement vetoes both.
        if full is False or crop is False:
            self.consecutive = 0
            return None
        self.consecutive = self.consecutive + 1 if crop is True else 0
        if full is True:
            return "full"
        return "crop_twice" if self.consecutive >= 2 else None


class SheetReader:
    """One OCR worker. Never reuse a recognition after the write being checked."""

    def __init__(self, engine, verifier=None):
        self.engine = engine
        self.verifier = verifier
        self.cache = {}

    def read_cell(self, image, box, expected):
        from ..perception.fields.field_rescan import ink_patch

        if self.verifier is None:
            return None
        l, t, r, b = box
        crop = ink_patch(image[t:b, l:r])
        if crop is None:
            return None
        ((text, score),) = self.verifier.recognize([crop])
        return numeric_text(text) == expected if 0.93 <= score <= 1 and text.strip() else None

    def __call__(self, image):
        import cv2 as cv

        boxes = [tuple(map(int, b)) for b in self.engine.detect(image)[:72]]
        rois = [image[t:b, l:r] for l, t, r, b in boxes]
        tiny = [cv.resize(roi, (48, 16), interpolation=cv.INTER_AREA) for roi in rois]
        old = [self.cache.get(box) for box in boxes]
        missing = [i for i, last in enumerate(old) if not last or cv.norm(last[0], tiny[i], cv.NORM_INF) >= 14]
        fresh = dict(zip(missing, self.engine.recognize([rois[i] for i in missing]), strict=True))
        self.cache = {box: (tiny[i], fresh[i]) if i in fresh else old[i] for i, box in enumerate(boxes)}
        return [dict(text=v, confidence=c, box=list(box)) for box, (_, (v, c)) in self.cache.items() if v and c >= 0.80]

    def fresh(self, image):
        self.cache.clear()
        return self(image)


def _input(plan, version, item):
    from ..perception.fields.field_transfer import decision_input

    return ("field", version, (item["row"], item["column"]), item["value"], *decision_input(plan, item))


class SheetObserver:
    def __init__(self, text, plan, complete, reader, selector, report, now):
        from ..perception.decision_memory import DecisionMemory
        from ..perception.fields.field_transfer import Transfer
        from ..perception.fields.speech_context import SpeechContext
        from ..perception.regions_fast import discover
        from ..perception.semantic import SemanticStream

        self.stream = SemanticStream(uuid4().hex, max_gap_ms=250, detector=discover)
        self.speech = SpeechContext()
        self.workers = ThreadPoolExecutor(max_workers=3, thread_name_prefix="field-reasoning")
        self.ocr_pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="field-reader")
        self.form = Transfer(text, plan, self.log, complete=complete)
        self.selector, self.reader = selector, reader
        self.memory = DecisionMemory(selector.prepare, clock=now) if hasattr(selector, "prepare") else None
        self.form.forecast_enabled = self.memory is not None
        self.report = report
        self.report.field_exits = []
        self.form.on_retire = self._record_exit
        self.counts = report.counts
        self.source = None
        self.choice = self.chosen = self.ocr = None
        self.next_read = 0
        self.after_write = None
        self.fresh_after = None
        self.readback = Readback()
        self.owed = {}
        self._now_ms = now
        self._received_ms = self._published_ms = 0.0
        self._speech_received_ms = 0.0
        self.quiet_since = None
        self.seq = 0

    def _record_exit(self, reason, state, grid):
        """Count retired requests once, including resets mid-edit. No text or coordinates."""
        form = self.form
        self.counts["exit_" + reason] += 1
        if len(self.report.field_exits) >= 128:
            self.counts["exit_not_recorded"] += 1
            return

        def age(t):
            return None if t is None else round(state["ms"] - t)

        status = (grid or {}).get("reason")
        self.report.field_exits.append(
            dict(
                seq=state["seq"],
                reason=reason,
                revision=self.speech.revision,
                grid=status if status in (None, "observed", "unclassified", "no_grid", "competing_grids") else "other",
                grid_age_ms=age(form.last_grid),
                since_enter_ms=age(self.after_write),
                requests=form.requests,
                targets=len(form.targets),
                sums=len(form.sums),
                comparison=bool(form.comparison),
                parsing=bool(form.pending),
                deferred=len(form.deferred),
                sent=len(form.sent),
                verified_sent=len(form.sent & form.verified),
                unsettled=len(form.sent - form.verified),
                committed=form.committed,
            )
        )

    def log(self, *, event, **kw):
        self.counts[event] += 1
        if event == "field_verified" and kw.get("dispatched"):
            self.counts["verified_sent"] += 1

    def close(self):
        self.ocr_pool.shutdown(wait=False, cancel_futures=True)
        self.workers.shutdown(wait=False, cancel_futures=True)
        if self.memory:
            self.memory.close(wait=False)
            self.counts.update({"memory_" + k: v for k, v in self.memory.stats.items()})

    def _read(self, image, state):
        from ..perception.fields import field_rescan

        form = self.form
        rescan = getattr(form.recovery, "rescan", None)
        self.full_read = None
        current = state
        if self.ocr is not None:
            job, sample = self.ocr
            if not job.done():
                return state
            batch = job.result()
            self.ocr = None
            self.counts["ocr"] += 1
            if self.after_write is None or sample.ms > self.after_write:
                rows = batch.rows if isinstance(batch, field_rescan.Batch) else batch
                n = self.stream.annotate(sample, rows, kind="text")
                self.counts["observed_text"] += n
                accepted = self.stream.accepted_text(sample) if n else ()
                if self.owed and self.witness.after_enter(sample.image) and self.witness.after_enter(image):
                    l, t, r, b = self.witness.box
                    numbers = [
                        numeric_text(row["text"])
                        for row in accepted
                        if l < (row["box"][0] + row["box"][2]) / 2 < r and t < (row["box"][1] + row["box"][3]) / 2 < b
                    ]
                    self.full_read = numbers == [self.expected] if numbers else None
                    self.counts["direct_match" if self.full_read else "direct_miss"] += 1
                if rescan and isinstance(batch, field_rescan.Batch):
                    rescan.submit(state, sample, batch, accepted)
                table = getattr(form.recovery, "table", None)
                if table:
                    table.submit(state, sample, accepted, rows)
                if form._reception:
                    form._reception.stage(state, sample, accepted, rows)
                if n and form.paused_panel:
                    current = form.paused_panel.delivery(state, sample, accepted, rows) or state
        if state["ms"] >= self.next_read:
            sample = self.stream.sample(image)
            if self.fresh_after is not None:
                if sample.ms <= self.fresh_after:
                    return current
                self.fresh_after = None
                fn = self.reader.fresh
                self.next_read = 0
            else:
                fn = self.reader
                self.next_read = sample.ms + 420
            if rescan and rescan.request:
                job = self.ocr_pool.submit(field_rescan.read, fn, self.reader.engine, rescan.request, sample)
            else:
                job = self.ocr_pool.submit(fn, sample.image)
            self.ocr = job, sample
        return current

    def _choose(self, item):
        from ..perception.fields import field_transfer

        form = self.form
        if self.choice:
            job, key = self.choice
            if not job.done():
                return None
            self.chosen = key, job.result()
            self.counts["decisions"] += 1
            self.choice = None
        candidate = item or form.early_copy
        if not candidate or not self.speech.current:
            return None
        key = (
            form.version,
            self.speech.revision,
            candidate["token"],
            candidate["utterance"],
            str(candidate.get("status")),
            tuple(candidate["box"]),
        )
        if self.chosen and self.chosen[0] == key:
            result = self.chosen[1]
            if item and result["review"] is False and result["selection"] == "apply":
                return item
            self.counts["wait_choice"] += 1
        else:
            pool = self.workers
            if self.memory and candidate["kind"] == "copy":
                pool = self.memory.route(pool, *_input(form.plan, form.version, candidate))
            self.choice = pool.submit(field_transfer.choose, self.selector, form.plan, candidate), key
        return None

    def _receive(self, ms, events):
        """Apply revocations now. Never backdate new intent to a queued image."""

        def timestamp(value):
            return type(value) in (int, float) and isfinite(value) and value >= 0

        try:
            received = self._now_ms()
            if not timestamp(received) or received < self._received_ms or not timestamp(ms) or ms > received:
                raise ValueError("inconsistent observation clock")
            self._received_ms = received
            for event in events:
                if event["kind"] in ("gap", "error"):
                    continue  # Negative evidence needs no timestamp.
                published = event.get("published_ms", received)
                end = event.get("end_ms")
                onset = event.get("t0_ms")
                if (
                    not timestamp(published)
                    or not self._published_ms <= published <= received
                    or not timestamp(end)
                    or end > published
                    or (onset is not None and (not timestamp(onset) or onset > end))
                ):
                    raise ValueError("inconsistent speech clock")
                if "published_ms" in event:
                    self._published_ms = published
            revision = self.speech.revision
            self.speech.update(events)
        except Exception:
            self.quiet_since = self.chosen = None
            self.speech.update([{"kind": "error"}])
            raise
        if revision != self.speech.revision:
            self.chosen = None
            # A following onset can end the quiet period in the same batch
            # without removing the preceding final from speech history.
            self._speech_received_ms = received
            self.quiet_since = received if self.speech.current else None
            self.counts["speech_updates"] += 1
        self.counts["packets"] += len(events)
        if any(e["kind"] == "error" for e in events):
            raise ValueError("audio failed")

    def observe(self, frame, ms, events, editing):
        import cv2 as cv
        import numpy as np
        from ..perception.table_grid import measure_grid

        d = frame.display
        identity = (d.display_id, d.x, d.y, d.width_pt, d.height_pt, d.scale, frame.width, frame.height)
        if self.source is not None and identity != self.source or frame.seq <= self.seq:
            raise ValueError("capture source changed")
        self.source, self.seq = identity, frame.seq
        self._receive(ms, events)
        image = cv.imdecode(np.frombuffer(frame.jpeg, np.uint8), cv.IMREAD_COLOR)
        if image is None or image.shape[:2] != (frame.height, frame.width):
            raise ValueError("capture mismatch")
        # Preserve visual continuity, but wait for post-receipt pixels before
        # binding a new utterance to a row, column or source value.
        observe_only = editing or ms < self._speech_received_ms
        job = None if observe_only else self.workers.submit(measure_grid, image)
        state = self.stream.feed(image, ms, seq=frame.seq)
        self.counts["frames"] += 1
        if state["reset"]:
            self.counts["reset_" + state["reset"]] += 1
            self.chosen = None
            self.readback = Readback()
        if self.memory:
            self.memory.advance(state, self.speech)
        if observe_only:
            # A reset still invalidates the old table, including when a gap
            # and a new final arrive together. Both paths stop before matching.
            if state["reset"] or self.form.audio_generation not in (None, self.speech.discontinuities):
                self.form.observe(image, state, self.speech, self.workers)
            return image, state, None
        view = self._read(image, state)
        if self.owed:
            # Pre-Enter pixels (including a visible but uncommitted edit)
            # can never be the observation confirming a committed value.
            l, t, r, b = self.witness.box
            view = dict(
                view,
                objects=[
                    o
                    for o in view["objects"]
                    if not o.get("text")
                    or o.get("evidence", {}).get("text", {}).get("ms", -1) > self.after_write
                    or not (l < (o["box"][0] + o["box"][2]) / 2 < r and t < (o["box"][1] + o["box"][3]) / 2 < b)
                ],
            )
        before = self.form.version
        active = bool(self.form.targets or self.form.sums or self.form.comparison)
        item = self.form.observe(image, view, self.speech, self.workers, job.result())
        if active and before != self.form.version and not self.form.fingerprint:
            self.counts["lost_work_reset" if state["reset"] else "lost_work_view"] += 1
        if not item:
            if not self.form.fingerprint:
                reason = "layout"
            elif self.form.pending or self.form.deferred or not self.speech.ready:
                reason = "speech"
            elif not (self.form.targets or self.form.sums or self.form.comparison):
                reason = "request"
            elif self.form.paused_panel or self.form.recovery:
                reason = "recover"
            elif self.form.committed:
                reason = "submitted"
            else:
                reason = "match"
            self.counts["no_offer_" + reason] += 1
        if self.owed:
            proof = None
            if ms > self.after_write and self.witness.after_enter(image):
                crop = self.reader.read_cell(image, self.witness.box, self.expected)
                if crop is True:
                    self.counts["cell_matches"] += 1
                if crop is False or self.full_read is False:
                    self.counts["read_conflict"] += 1
                proof = self.readback.observe(self.full_read, crop)
            else:
                self.readback = Readback()
            for token, scope in list(self.owed.items()):
                if proof:
                    self.counts["read_back"] += 1
                    self.report.transactions[scope[1]]["read_seq"] = frame.seq
                    self.report.transactions[scope[1]]["proof"] = proof
                    del self.owed[token]
                elif self.form.fingerprint and set(scope[0]).isdisjoint(self.form.fingerprint[0]):
                    self.counts["unresolved_prior_table"] += 1
                    del self.owed[token]
            if self.owed:
                self.counts["pending_read"] += 1
                return image, state, None
        if not item and self.memory and self.form.forecast and not self.choice:
            self.memory.anticipate(
                *_input(self.form.plan, self.form.version, self.form.forecast[0]), capture=self.form.forecast_stamp
            )
        if item:
            self.counts["candidates"] += 1
        return image, state, self._choose(item)

    def sent(self, item, when, entry, witness=None):
        form = self.form
        if item["kind"] != "finish":
            self.witness = witness
            self.expected = form.preview.expected[item["row"], item["column"]][0]
        if self.memory and form.forecast and form.forecast[1] and item["kind"] == "copy":
            self.memory.anticipate(*_input(form.plan, form.version, form.forecast[1]), capture=form.forecast_stamp)
        form.receipt(item)
        self.chosen = None
        if item["kind"] != "finish":
            self.readback = Readback()
            self.owed[item["token"]] = (form.fingerprint[0], entry)
            self.fresh_after = self.after_write = when
            self.next_read = 0


class EditLedger:
    """Permit another location after a revision, but never another issued write."""

    def __init__(self):
        self.located = set()
        self.issued = set()

    def locate(self, scope, revision):
        key = (scope, revision)
        if scope in self.issued or key in self.located:
            return False
        self.located.add(key)
        return True

    def consume(self, scope):
        self.issued.add(scope)


class FieldPointer:
    name = "local:visible-sheet"

    def __init__(self, task, plan, complete, reader, selector, poll, *, max_clicks, max_edits, report, permit):
        self.task, self.plan, self.complete = task, plan, complete
        self.reader, self.selector, self.poll = reader, selector, poll
        self.max_clicks, self.max_edits = max_clicks, max_edits
        self.report = report
        self.permit = permit
        self.pending = None
        self.started = False
        self.deferred = []
        self.observer = None
        self.report.transactions = []

    def min_interval(self):
        return 0.155

    def current(self):
        ticket = self.pending
        if ticket is None:
            return False
        self.deferred.extend(self.poll())
        return (
            not self.deferred
            and self.permit(ticket.purpose or ticket.proposal.kind) is True
            and ticket.valid(self.clock.now(), self.observer.speech.revision)
        )

    async def confirm(self, cmd, verdict):
        # The owner of the isolated fixture must grant the exact operation.
        # Never answer a forced request, a second approval or a stale action.
        p = self.pending
        if not p or self.asked or not p.matches(cmd, verdict) or not self.current():
            return False
        self.asked = True
        if not self.current():
            return False
        self.report.counts["surface_permissions"] += 1
        return True

    async def _post(self, proposal, frames, dispatch, should_stop, deadline, purpose):
        if self.permit(purpose) is not True:
            return False
        self.asked = False
        self.pending = Ticket(
            proposal, frames, should_stop, min(self.deadline, deadline), self.observer.speech.revision, purpose
        )
        try:
            return await dispatch(proposal)
        finally:
            self.pending = None

    async def point(self, instruction, *, frames, dispatch, should_stop, stop_after_press=False):
        from ..perception.cell_focus import CellFocus

        if self.started or instruction != self.plan["action"] or stop_after_press:
            return PointResult("impossible", "no live single-use request")
        self.started = True
        result = PointResult("timeout")
        # ASR publishes perf_counter milliseconds. Map the session clock into
        # that domain once for frame capture, receipt, memory and input times.
        offset = perf_counter() - self.clock.now()

        def stamp(v):
            return (offset + v) * 1000

        obs = self.observer = SheetObserver(
            self.task,
            self.plan,
            self.complete,
            self.reader,
            self.selector,
            self.report,
            lambda: stamp(self.clock.now()),
        )
        counts = self.report.counts
        phase = "seek"
        epoch = revision = since = until = 0
        ledger = EditLedger()
        prior = None
        while_status = "timeout"
        try:
            while self.clock.now() < self.deadline:
                if should_stop():
                    while_status = "stopped"
                    break
                f = await frames.wait_for(lambda frame: frame.seq > obs.seq, timeout=0.12)
                if f is None:
                    continue
                events = self.deferred + self.poll()
                self.deferred = []
                image, state, item = await asyncio.to_thread(obs.observe, f, stamp(f.t), events, phase != "seek")
                result.steps += 1
                now = self.clock.now()
                if should_stop() or now >= self.deadline:
                    while_status = "stopped"
                    break
                if phase != "seek":
                    if obs.speech.revision != revision or state["epoch"] != epoch or state["reset"] or now >= until:
                        counts[phase + "_revoked"] += 1
                        if phase == "enter":
                            while_status = "unresolved_input"
                            break
                        phase = "seek"
                        continue
                    if f.t <= since:
                        continue
                if phase == "seek" and item is None:
                    continue
                if phase == "seek":
                    endpoint = self.plan.get("finish")
                    ended = bool(endpoint and visible_endpoint(endpoint[1], state))
                    quiet = state["ms"] - obs.quiet_since if obs.quiet_since is not None else None
                    reason = wait_reason(item["kind"], bool(endpoint), ended, quiet)
                    if reason:
                        counts[reason] += 1
                        continue
                    if endpoint and not ended:
                        counts["before_endpoint"] += 1
                if frames.newest() is not f or not 0 <= now - f.t <= (0.084 if phase == "seek" else 0.119):
                    counts["late_" + phase] += 1
                    continue
                self.deferred.extend(self.poll())
                if self.deferred:
                    counts["speech_changed"] += 1
                    continue
                if phase == "seek":
                    if counts["clicks"] >= self.max_clicks:
                        while_status = "budget"
                        break
                    finishing = item["kind"] == "finish"
                    if not finishing and counts["typed"] >= self.max_edits:
                        while_status = "budget"
                        break
                    scope = (obs.form.fingerprint, item["token"])
                    if not finishing:
                        if not safe_number(item["value"]) or not obs.form.preview:
                            counts["unbound"] += 1
                            continue
                        anchors = [
                            box
                            for name, box in obs.form.anchors
                            if name in (item["row"].casefold(), item["column"].casefold())
                        ]
                        try:
                            witness = CellFocus(image, item["box"], anchors)
                            if witness.already_selected:
                                # Enter can select the next cell without another click.
                                # A persistent grid border alone proves nothing.
                                if not prior or prior[0] != state["epoch"]:
                                    counts["static_outline"] += 1
                                    continue
                                witness = CellFocus(prior[1], item["box"], anchors)
                                if not witness.focused(image):
                                    counts["static_outline"] += 1
                                    continue
                        except ValueError:
                            counts["missing_anchors"] += 1
                            continue
                    edit = item
                    revision, epoch = obs.speech.revision, state["epoch"]
                    if not ledger.locate(scope, revision):
                        counts["already_attempted"] += 1
                        continue
                    prior = (epoch, image)
                    x, y = map(int, item["point"])
                    proposal = BoundClick(f, x, y)
                    entry = len(self.report.transactions)
                    self.report.transactions.append(dict(kind=item["kind"], click_seq=f.seq, revision=revision))
                    if finishing:
                        ledger.consume(scope)
                elif phase == "type":
                    if not witness.focused(image):
                        counts["focus_missed"] += 1
                        continue
                    proposal = BoundType(f, edit["value"])
                    ledger.consume(scope)
                    self.report.transactions[entry]["type_seq"] = f.seq
                else:
                    if not witness.editing(image):
                        counts["edit_missed"] += 1
                        continue
                    proposal = BoundEnter(f)
                    self.report.transactions[entry]["enter_seq"] = f.seq
                counts["proposals"] += 1
                purpose = "finish" if phase == "seek" and finishing else proposal.kind
                if not await self._post(
                    proposal, frames, dispatch, should_stop, self.deadline if phase == "seek" else until, purpose
                ):
                    while_status = "rejected"
                    break
                since = self.clock.now()
                until = since + 1.15
                counts["pressed"] += 1
                if phase == "seek":
                    counts["clicks"] += 1
                    if finishing:
                        obs.sent(edit, stamp(since), entry)
                        counts["finished_forms"] += 1
                    else:
                        phase = "type"
                elif phase == "type":
                    counts["typed"] += 1
                    phase = "enter"
                else:
                    counts["entered"] += 1
                    obs.sent(edit, stamp(since), entry, witness)
                    phase = "seek"
            result.status = "timeout" if while_status == "timeout" else "stopped"
            result.detail = while_status
            self.report.pointer_status = while_status
            return result
        finally:
            if not self.report.pointer_status:
                self.report.pointer_status = "error"
            self.pending = None
            await asyncio.to_thread(obs.close)
