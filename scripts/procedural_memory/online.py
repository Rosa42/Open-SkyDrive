"""Reviewed plans use the existing desktop Controller and Journal.

Selection is advisory. Every supported action carries a short-lived fence to
the P0 worker. A model, recorder and background miner are never on this path.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
import time

from screen_control.core import Refused, Request
from screen_control.loop import Controller, Step
from screen_control.skills import Skill, template
from screen_control.workflow import Plan

from .catalog import Catalog
from .contract import Pattern, Profile, assert_id, normalize
from .effects import Effects
from .release import ensure_current


def _now():
    return time.time_ns() // 1_000_000


def _require(condition):
    if not condition:
        raise Refused("记忆版本、授权或目标状态不可确认，已停止")


@dataclass(frozen=True)
class Decision:
    profile: Profile
    identity: str
    epoch: int
    program: str | None
    version: int
    pattern: Pattern
    candidates: tuple[str, ...]

    rules: tuple[str, ...]
    recoveries: tuple[str, ...]
    semantics: tuple[str, ...]

    @property
    def used_versions(self):
        return self.candidates[:1] + self.rules + self.recoveries + self.semantics

    def workflow(self):
        p = self.pattern
        steps = tuple(Step("set", self.profile.fields[i]) for i in p.fields) + (
            Step("invoke", self.profile.buttons[p.button], expect=self.profile.states["ready"]),
        )
        template(steps)
        skill = Skill(self.profile.scope, self.profile.goal, self.version, steps)
        return Plan(self.profile.scope, (skill,))


@dataclass(frozen=True)
class Outcome:
    task: str
    status: str
    reason: str
    trace: str | None
    recorded_feedback: bool


class Planner:
    """One approved profile per application/intent; eligibility precedes scoring."""

    def __init__(self, root: Path):
        self.root = Path(root).resolve()
        self.catalog = Catalog(self.root / "catalog.sqlite", create=False)
        self.effects = Effects.for_library(self.root / "effects.sqlite", self.catalog)

    def plan(self, profile: Profile, button: int) -> Decision:
        # The caller, not history, chooses the authorized effect. Reuse can
        # reorder its named fields but never drop, insert, or change an effect.
        expected = tuple(range(len(profile.fields)))
        fallback = Pattern("program", expected, button, "none", "any")
        fallback.check(profile)
        with self.catalog.planning(profile.key, button) as current:
            return self._select(profile, button, expected, fallback, current)

    def _select(self, profile, button, expected, fallback, current):
        epoch = current.epoch()
        programs = current.rank(profile.key, button=button, now=_now())
        constraints = current.guards(profile.key, button)
        related = current.related(profile.key, button)
        rows = []
        for entry in programs:
            p = entry.pattern
            p.check(profile)
            if p.button == button and sorted(p.fields) == list(expected) and p.when == "any":
                rows.append(entry)
                if len(rows) >= 20:
                    break
        winner = rows[0] if rows else None
        if winner and current.uncertain(winner.mid, now=_now()):
            raise Refused("近期结果不明比例过高，须独立重验程序")
        for entry in constraints + related:
            entry.pattern.check(profile)
        result = Decision(
            profile,
            self.catalog.identity(),
            epoch,
            winner.mid if winner else None,
            winner.version if winner else 0,
            winner.pattern if winner else fallback,
            tuple(row.mid for row in rows),
            tuple(row.mid for row in constraints),
            tuple(
                row.mid
                for row in related
                if row.pattern.kind == "recovery" and row.pattern.when == "checking" and row.pattern.wait_for == "valid"
            ),
            tuple(
                row.mid
                for row in related
                if row.pattern.kind == "semantic" and sorted(row.pattern.fields) == list(expected)
            ),
        )
        inspected = tuple(e for e in rows[:1] + constraints + related if e.mid in result.used_versions)
        ensure_current(self.root, result.identity, result.used_versions, now=_now(), entries=inspected)
        result.workflow()
        return result

    def run(self, plan, values, source, w, epoch, journal, stop, *, approved, task, obj, record=False):
        _require(approved is True and type(record) is bool and type(plan) is Decision)
        assert_id(task)
        assert_id(obj)
        _require(self.plan(plan.profile, plan.pattern.button) == plan)
        _require(len(values) == len(plan.profile.fields) and not stop.is_set())
        steps = plan.workflow().bind(tuple(values[i] for i in plan.pattern.fields))
        _require(source.profile == plan.profile)
        if journal.pending(w):
            raise Refused("原窗口尚有待核对的动作")
        self.effects.begin(task, obj, plan.profile.key, plan.program, now=_now())
        policy = _Run(self, plan, task, source, stop)
        return policy.execute(steps, w, epoch, journal, record)


@dataclass(frozen=True)
class Fence:
    root: Path
    task: str
    profile: dict
    identity: str
    epoch: int
    binding: object
    values: tuple[tuple[int, str], ...] = field(repr=False)
    state: str
    kind: str
    slot: int
    wait: bool
    versions: tuple[str, ...]
    journal_id: str


@dataclass(frozen=True)
class MemoryRequest(Request):
    memory_fence: Fence = field(kw_only=True, repr=False)


def guarded_prepare(req, frame, prepare, check=None, *, stopped=lambda: False):
    """Invoked inside worker.act. No OCR, pointer, keystroke or no-op fallback."""
    _require(type(req) is MemoryRequest)
    f = req.memory_fence
    profile = Profile(**f.profile)
    effects = Effects(f.root / "effects.sqlite", create=False, identity=f.journal_id)
    catalog = Catalog(f.root / "catalog.sqlite", create=False)
    _require(f.kind in ("edit", "invoke") and f.state in profile.states)
    edit = f.kind == "edit"
    names = profile.fields if edit else profile.buttons
    _require(0 <= f.slot < len(names) and names[f.slot] == req.label and req.kind == ("set" if edit else "invoke"))
    if check is None:
        from .native import recheck

        _require(f.binding.window == req.target and frame.epoch == f.binding.epoch)
        index = f.slot if edit else len(profile.fields) + f.slot
        _require(f.binding.runtime[index] == req.runtime)

        def check(profile, w, binding, values, state):
            recheck(profile, w, binding, values, state, button=None if edit else f.slot)

    route, original_guard, send, verify = prepare()
    _require(route == "P0" and send is not None and (verify is not None) == edit)

    def guard():
        original_guard()
        check(profile, req.target, f.binding, f.values, f.state)
        effects.require_pending(f.task, f.kind, f.slot)
        if not edit:
            _require(f.state not in ("invalid", "ready") and (not f.wait or f.state == "valid"))
            _require(not any(g.pattern.when == f.state for g in catalog.guards(profile.key, f.slot)))
        _require(catalog.check_epoch(f.identity, f.epoch))
        ensure_current(f.root, f.identity, f.versions, now=_now())

    def commit():
        # Serialize the last version check with publication/revocation.
        # Lock order: effects then catalog. No other writer is called here.
        with effects.sending(f.task, f.kind, f.slot), catalog.publication_lock(f.identity, f.epoch):
            original_guard()
            check(profile, req.target, f.binding, f.values, f.state)
            ensure_current(f.root, f.identity, f.versions, now=_now())
            _require(not stopped())
            send()

    return route, guard, commit, verify


class _Run:
    def __init__(self, planner, decision, task, source, stop):
        self.owner, self.decision, self.task = planner, decision, task
        self.effects, self.catalog = planner.effects, planner.catalog
        self.profile, self.pattern = decision.profile, decision.pattern
        self.source, self.binding, self.stop = source, source.binding, stop
        self.completed = []
        self.guards = set()
        self.recoveries = set()
        self.last_frame = None
        self.session = self.recorder = None
        self.seq = 0
        self.reason = "blocked"
        self.started = False
        self.last_state = None

    def _trace(self, kind, slot, state):
        if self.recorder is None:
            return
        try:
            self.seq += 1
            self.recorder.append(
                self.session, self.seq, kind, slot, state, now=_now(), actor="app" if kind == "state" else "skydive"
            )
        except (OSError, sqlite3.Error, ValueError):
            self.recorder = None
            self.effects.note(self.task, "recording_gap")

    def _state(self, snap):
        _require(self.source.binding == self.binding and snap.uia)
        # The native form reader always collects UIA anew, including the final independent read.
        _require(snap.uia_capture == (snap.frame.seq, snap.frame.taken))
        if self.last_frame is not None:
            _require(snap.frame.seq > self.last_frame.seq and snap.frame.taken > self.last_frame.taken)
        self.last_frame = snap.frame
        labels = {normalize(v): k for k, v in self.profile.states.items()}
        found = [
            labels[normalize(i.label)]
            for i in snap.items
            if i.role == "text" and i.allowed and i.source == "uia" and normalize(i.label) in labels
        ]
        _require(len(found) == 1)
        state = found[0]
        # Only the terminal, independently confirmed outcome may teach success.
        if state != self.last_state and state != "ready":
            self._trace("state", -1, state)
            self.last_state = state
        return state

    def _current(self):
        _require(not self.stop.is_set())
        d = self.decision
        _require(self.catalog.check_epoch(d.identity, d.epoch))

    def before(self, step, first, observe):
        self._current()
        state = self._state(first)
        if step.kind == "set":
            _require(state not in ("ready", "invalid"))
            return first
        self.source.verify(tuple(self.completed))
        deadline = time.monotonic() + 3
        while True:
            _require(state not in ("ready",))
            rules = self.catalog.guards(self.profile.key, self.pattern.button)
            for rule in rules:
                if rule.pattern.when == state and rule.mid not in self.guards:
                    self.guards.add(rule.mid)
                    self.effects.note(self.task, "guard", rule.mid)
            if state == "invalid":
                self.reason = "invalid"
                raise Refused("核验失败，已停止")
            # Recovery may re-observe a pending validation. Never re-invoke.
            if state == "checking" and not self.recoveries:
                for mid in self.decision.recoveries:
                    self.effects.note(self.task, "recovery", mid)
                    self.recoveries.add(mid)
            must_wait = self.pattern.wait_for == "valid" or bool(self.guards or self.recoveries)
            if not must_wait or state == "valid":
                self.wait = must_wait
                return first
            if state != "checking" or self.stop.wait(0.025) or time.monotonic() >= deadline:
                self.reason = "timeout"
                raise Refused("未能确认校验状态")
            self._current()
            first = observe(after=first.frame.taken, timeout=max(0.001, deadline - time.monotonic()))
            _require(time.monotonic() < deadline)
            state = self._state(first)

    def reserve(self, req, snap):
        self._current()
        state = self._state(snap)
        _require(state not in ("invalid", "ready"))
        values = tuple(self.completed)
        if req.kind == "set":
            kind, slot, wait = "edit", self.profile.fields.index(req.label), False
            values += ((slot, ""),)
        else:
            kind, slot, wait = "invoke", self.pattern.button, self.wait
            _require(req.kind == "invoke" and (not wait or state == "valid"))
            _require(not any(r.pattern.when == state for r in self.catalog.guards(self.profile.key, slot)))
        self.source.verify(values)
        self.effects.reserve(self.task, kind, slot)
        self.started = True
        d = self.decision
        fence = Fence(
            self.owner.root,
            self.task,
            self.profile.as_dict(),
            d.identity,
            d.epoch,
            self.binding,
            values,
            state,
            kind,
            slot,
            wait,
            d.used_versions,
            self.effects.identity,
        )
        return MemoryRequest(**vars(req), memory_fence=fence)

    def dispatched(self, req, result):
        if result.status in ("sent", "verified"):
            f = req.memory_fence
            _require(result.route == "P0" and result.status == "sent")
            self._trace(f.kind, f.slot, f.state)
        else:
            self._trace("gap", -1, "unknown")

    def readback(self, snap, sent):
        _require(snap.frame.taken > sent)
        state = self._state(snap)
        self.source.verify(tuple(self.completed))
        if state == "invalid":
            self.reason = "invalid"
            raise Refused("操作后校验未通过，请核对")

    def _after(self, step, w, epoch, journal, action_id):
        # Acknowledgment and first sight of an expected label are insufficient.
        after = time.monotonic()
        snap = self.source.read(self.stop, after=after)
        snap.frame.fresh(w, epoch)
        _require(snap.frame.taken > after and not self.stop.is_set())
        state = self._state(snap)
        if step.kind == "set":
            kind, slot = "edit", self.profile.fields.index(step.label)
            self.completed.append((slot, step.text))
        else:
            kind, slot = "invoke", self.pattern.button
            _require(state == "ready")
        self.source.verify(tuple(self.completed), expected="ready" if kind == "invoke" else None)
        _require(not self.stop.is_set() and journal.confirm(w, action_id))
        self.effects.confirm(self.task, kind, slot)

    def execute(self, steps, w, epoch, journal, record):
        from .trace import TraceStore

        d = self.decision
        if record:
            try:
                recorder = TraceStore(self.owner.root / "traces.sqlite")
                self.session = recorder.start(self.profile, "skydive", consent=True, now=_now(), origin=self.task)
                self.recorder = recorder
            except (OSError, sqlite3.Error, ValueError):
                self.effects.note(self.task, "recording_gap")
        control = Controller(journal, self.stop, memory=self)
        try:
            self.effects.note(self.task, "program" if d.program else "fallback", d.program)
            for i, step in enumerate(steps):
                control.perform(step, self.source, w, epoch, f"{self.task}.{i}")
                self._after(step, w, epoch, journal, f"{self.task}.{i}")
            status = "verified"
            self.reason = "ok"
        except (Refused, OSError, sqlite3.Error, ValueError):
            status = "blocked"
            if self.stop.is_set():
                self.reason = "stopped"
            self._trace("gap", -1, "unknown")
        status = self.effects.finish(self.task, status, reason=self.reason)
        if status == "verified":
            self._trace("state", -1, "ready")
        if self.recorder is not None:
            try:
                self.recorder.finish(self.session, now=_now())
            except (OSError, sqlite3.Error, ValueError):
                self.effects.note(self.task, "recording_gap")
        used = self.guards | self.recoveries
        if self.started and d.program:
            used.add(d.program)
        recorded = bool(used)
        for mid in sorted(used):
            # A lost acknowledgement never proves either success or failure.
            outcome = "success" if status == "verified" else "unknown"
            if mid == d.program and self.reason == "invalid":
                outcome = "failure"
            try:
                self.catalog.record(mid, self.task, outcome, now=_now())
            except (OSError, sqlite3.Error, ValueError):
                recorded = False
        if used and not recorded:
            self.effects.note(self.task, "feedback_gap")
        return Outcome(self.task, status, self.reason, self.session, recorded)
