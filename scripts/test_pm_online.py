"""Controller path with a model-free, hostile test transport. No live desktop."""

from dataclasses import replace
import time
from threading import Event
from uuid import uuid4
from unittest.mock import patch

import pytest

from procedural_memory.release import Proof, Release, Trial
from procedural_memory.contract import Profile
from procedural_memory.effects import Effects
from procedural_memory.online import Planner, guarded_prepare
from procedural_memory.trace import TraceStore
from screen_control.core import Frame, Journal, Refused, Window, execute
from screen_control.scene import Snapshot, Element

APP = Profile(
    "sample.exe/form",
    "v1",
    "run",
    ("Input",),
    ("Run",),
    {n: n.title() for n in ("idle", "checking", "valid", "invalid", "ready")},
)
W = Window(100, 2, 3, "form")


def uid():
    return uuid4().hex


class World:
    def __init__(self):
        self.binding = 1
        self.seq = 0
        self.state = "idle"
        self.text = ""
        self.calls = 0
        self.edits = 0
        self.early = 0
        self.wait = 4
        self.drift = ""
        self.profile = APP

    def read(self, stop, *, after=0, timeout=5, need_ocr=False):
        self.seq += 1
        if self.state == "checking":
            self.wait -= 1
            if self.wait <= 0:
                self.state = "valid"
        if self.calls and self.drift == "lost":
            raise Refused("readback lost")
        if self.drift == "stale" and self.calls:
            after = time.monotonic() - 10
        else:
            limit = max(after, getattr(self, "_taken", 0))
            while time.monotonic() <= limit:
                stop.wait(0.001)
            self._taken = after = time.monotonic()
        frame = Frame(W, (0, 0, 300, 200), "x", self.seq, after, None)
        items = [
            Element("Input", "edit", (0, 0, 50, 40), (11,)),
            Element("Run", "button", (5, 60, 70, 85), (22,)),
            Element(self.profile.states[self.state], "text", (0, 100, 90, 120), (33,)),
        ]
        if self.drift == "ambiguous":
            items.append(replace(items[0], key=(12,)))
        if self.calls and self.drift == "double_state":
            items.append(replace(items[-1], key=(34,)))
        return Snapshot(frame, tuple(items), True, False, uia_capture=(frame.seq, frame.taken))

    def verify(self, values, *, expected=None):
        if expected is not None and self.state != expected:
            raise Refused("changed")
        if any(i != 0 or self.text != value for i, value in values):
            raise Refused("values changed")

    def check(self, profile, w, binding, values, expected_state):
        if w != W or profile != self.profile or binding != self.binding or self.state != expected_state:
            raise Refused("stale")
        self.verify(values)

    def dispatch(self, path, req, frame, epoch, focus, stop):
        journal = Journal(path)

        def send():
            if req.kind == "set":
                self.edits += 1
                self.text = req.text
                self.state = "checking"
            elif self.state != "valid":
                self.early += 1
                self.state = "invalid"
            else:
                self.calls += 1
                self.state = "ready"
                if self.drift == "wrong":
                    self.text = "other"

        def prepare():
            verify = (lambda: self.text == req.text) if req.kind == "set" else None
            return "P0", lambda: None, send, verify

        return execute(
            req, journal, lambda: guarded_prepare(req, frame, prepare, self.check, stopped=stop.is_set), stop.is_set
        )


@pytest.fixture
def setup(tmp_path, monkeypatch):
    world = World()
    r = Release(tmp_path)
    c = r.catalog
    for mode, sequence in [
        ("demo", ["edit idle", "checking", "valid", "invoke valid", "ready"]),
        ("correction", ["edit idle", "checking", "invoke checking", "invalid", "valid", "invoke valid", "ready"]),
    ]:
        session = r.store.start(APP, mode, consent=True, now=now())
        for i, event in enumerate(sequence, 1):
            kind, sep, state = event.partition(" ")
            r.store.append(session, i, kind if sep else "state", 0 if sep else -1, state if sep else kind, now=now())
        r.store.finish(session, now=now())
    planner = Planner(tmp_path)
    journal = Journal(tmp_path / "actions.sqlite")
    monkeypatch.setattr("screen_control.loop.dispatch", world.dispatch)
    monkeypatch.setattr("local_llama.ensure_server", lambda: pytest.fail("local inference"))
    return world, c, planner, journal


def now():
    return time.time_ns() // 1_000_000


def publish(c, kind):
    r = Release(c.path.parent)
    d = next(d for d in r.drafts(now=now()) if d.pattern.kind == kind)
    trials = [("valid", "invoke", "ready", 1), ("valid", "wait", "valid", 0), ("checking", "wait", "valid", 0)]
    if kind in ("guard", "recovery"):
        trials.append(("checking", "invoke", "invalid", 0))
    report = Proof.for_draft(d, now=now(), trials=tuple(Trial(uid(), *t) for t in trials))
    return r.publish(d, APP, report, approved=True, now=now())


def run(planner, plan, world, journal, **kw):
    return planner.run(plan, ("synthetic-marker-7",), world, W, "x", journal, Event(), **kw)


@pytest.mark.parametrize("kinds", [(), ("program",), ("guard",), ("program", "guard")])
def test_four_routes_and_no_leak(setup, kinds, tmp_path):
    world, c, planner, journal = setup
    mids = {k: publish(c, k) for k in kinds}
    plan = planner.plan(APP, 0)
    assert plan.program == mids.get("program")
    obj, task = uid(), uid()
    result = run(planner, plan, world, journal, approved=True, task=task, obj=obj, record=True)
    assert result.status == ("verified" if kinds else "unknown")
    assert world.edits == 1 and world.calls == int(bool(kinds))
    assert world.early == int(not kinds)
    log = Effects(tmp_path / "effects.sqlite").recent()[0]
    assert log["task"] == task and log["status"] == result.status
    if kinds == ("guard",):
        assert {"memory": mids["guard"], "reason": "guard"} in log["notes"]
    if "program" in kinds:
        assert c.stats(plan.program, now=time.time_ns() // 1000000)["success_count"] == 1
    traces = TraceStore(tmp_path / "traces.sqlite")
    assert traces.sessions()[-1].mode == "skydive"
    assert any(e.kind == "edit" for e in traces.events(traces.sessions()[-1].session))
    for file in tmp_path.iterdir():
        if file.is_file():
            assert b"synthetic-marker-7" not in file.read_bytes()
    with pytest.raises((ValueError, Refused)):
        run(planner, plan, world, journal, approved=True, task=task, obj=obj)


@pytest.mark.parametrize("fault", ["wrong", "lost", "stale", "ambiguous", "double_state"])
def test_never_certifies_uncertain_effects(setup, fault):
    world, c, planner, journal = setup
    publish(c, "program")
    plan = planner.plan(APP, 0)
    world.drift = fault
    result = run(planner, plan, world, journal, approved=True, task=uid(), obj=uid())
    assert result.status not in ("verified", "noop")
    assert world.calls <= 1
    if fault == "ambiguous":
        assert world.edits == 0
    assert c.stats(plan.program, now=time.time_ns() // 1000000)["success_count"] == 0


def test_preflight_and_revoke_after_claim(setup):
    world, c, planner, journal = setup
    mid = publish(c, "program")
    plan = planner.plan(APP, 0)
    for bad in (False, 1, None):
        with pytest.raises((ValueError, Refused)):
            run(planner, plan, world, journal, approved=bad, task=uid(), obj=uid())
    original = Journal.claim

    def revoke(instance, req, route):
        original(instance, req, route)
        c.revoke(mid)

    with patch.object(Journal, "claim", revoke):
        result = run(planner, plan, world, journal, approved=True, task=uid(), obj=uid())
    assert result.status != "verified"
    assert world.edits == world.calls == 0
    with pytest.raises((ValueError, Refused)):
        run(planner, plan, world, journal, approved=True, task=uid(), obj=uid())


@pytest.mark.parametrize("fault", ["plain", "missing", "target", "text", "action_id"])
def test_memory_reservation_cannot_remove_the_fence_or_replace_the_approved_action(setup, monkeypatch, fault):
    from procedural_memory.online import _Run

    world, c, planner, journal = setup
    publish(c, "program")
    plan = planner.plan(APP, 0)
    reserve = _Run.reserve

    def corrupt(self, req, snap):
        guarded = reserve(self, req, snap)
        if fault == "plain":
            return req
        if fault == "missing":
            return replace(guarded, memory_fence=None)
        if fault == "target":
            return replace(guarded, target=Window(101, 2, 3, "form"))
        if fault == "text":
            return replace(guarded, text="other")
        return replace(guarded, action_id=uid())

    monkeypatch.setattr(_Run, "reserve", corrupt)
    monkeypatch.setattr("screen_control.loop.dispatch", lambda *args: pytest.fail("invalid dispatch"))
    result = run(planner, plan, world, journal, approved=True, task=uid(), obj=uid())
    assert result.status not in ("verified", "noop")
    assert world.edits == world.calls == 0


def test_no_authority_from_a_forged_plan(setup):
    world, c, planner, journal = setup
    publish(c, "program")
    p = planner.plan(APP, 0)
    with pytest.raises((ValueError, Refused)):
        run(planner, replace(p, program=None), world, journal, approved=True, task=uid(), obj=uid())
    assert not world.edits


def test_sensitive_arguments_blocked_before_dispatch(setup):
    world, c, planner, journal = setup
    with pytest.raises((ValueError, Refused)):
        planner.run(
            planner.plan(APP, 0),
            ("password-42",),
            world,
            W,
            "x",
            journal,
            Event(),
            approved=True,
            task=uid(),
            obj=uid(),
        )
    assert not world.edits


def test_deleted_authority_manifest_and_expiry(setup, tmp_path):
    from procedural_memory.trace import RETENTION_MS

    world, c, planner, journal = setup
    publish(c, "guard")
    with patch("procedural_memory.online._now", return_value=now() + RETENTION_MS):
        with pytest.raises((Refused, ValueError)):
            planner.plan(APP, 0)
    plan = planner.plan(APP, 0)
    (tmp_path / "reviews.sqlite").unlink()
    with pytest.raises((Refused, ValueError)):
        run(planner, plan, world, journal, approved=True, task=uid(), obj=uid())
    assert not world.edits


def test_no_silent_reset_of_tasks_on_journal_loss(setup, tmp_path):
    world, c, planner, journal = setup
    run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    (tmp_path / "effects.sqlite").unlink()
    with pytest.raises(ValueError):
        Planner(tmp_path)


def test_recovery_reobserves_and_never_retries_a_write(setup):
    world, c, planner, journal = setup
    recovery = publish(c, "recovery")
    semantic = publish(c, "semantic")
    plan = planner.plan(APP, 0)
    assert recovery in plan.recoveries and semantic in plan.semantics
    result = run(planner, plan, world, journal, approved=True, task=uid(), obj=uid())
    assert result.status == "verified" and world.calls == 1 and not world.early
    assert {"memory": recovery, "reason": "recovery"} in planner.effects.recent()[0]["notes"]
    assert c.stats(recovery, now=now())["success_count"] == 1


def test_confirm_first_effect_before_plan_can_claim_completion(setup):
    world, c, planner, journal = setup
    world.state = "ready"
    result = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    assert result.status == "blocked"
    assert not world.edits and not world.calls


def test_dispatch_round_trip_and_mid_flight_expiry(setup):
    import pickle
    from procedural_memory.trace import RETENTION_MS

    world, c, planner, journal = setup
    publish(c, "program")

    def transport(path, req, *args):
        obj = pickle.loads(pickle.dumps(req))
        assert req == obj and (not req.text or req.text not in repr(obj))
        with patch("procedural_memory.online._now", return_value=now() + RETENTION_MS):
            return world.dispatch(path, obj, *args)

    with patch("screen_control.loop.dispatch", transport):
        result = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    assert not world.edits and result.status != "verified"


def test_unconfirmed_ready_never_becomes_a_positive_draft(tmp_path, monkeypatch):
    r = Release(tmp_path)
    world = World()
    world.wait, world.drift = 0, "wrong"
    monkeypatch.setattr("screen_control.loop.dispatch", world.dispatch)
    planner = Planner(tmp_path)
    result = run(
        planner,
        planner.plan(APP, 0),
        world,
        Journal(tmp_path / "steps.sqlite"),
        approved=True,
        record=True,
        obj=uid(),
        task=uid(),
    )
    assert result.status == "unknown"
    assert not r.drafts(now=now())
    assert all(e.state != "ready" for e in r.store.events(result.trace))


def test_uncertain_recent_history_requires_independent_revalidation(setup):
    world, c, planner, journal = setup
    mid = publish(c, "program")
    for i in range(10):
        c.record(mid, uid(), "success" if i % 3 == 0 else "unknown", now=now())
    with pytest.raises(Refused):
        planner.plan(APP, 0)
    assert not world.edits


def test_no_plan_on_valid_looking_changed_pattern(setup):
    world, c, planner, journal = setup
    mid = publish(c, "program")
    with c._open(write=True) as db:
        db.execute("UPDATE memory SET body=replace(body, 'valid','none') WHERE mid=?", (mid,))
    with pytest.raises((Refused, ValueError)):
        planner.plan(APP, 0)


def test_failing_feedback_has_durable_note(setup):
    world, c, planner, journal = setup
    publish(c, "program")
    with patch.object(planner.catalog, "record", side_effect=OSError):
        result = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    assert result.status == "verified" and not result.recorded_feedback
    assert "feedback_gap" in {n["reason"] for n in planner.effects.recent()[0]["notes"]}


def test_last_guard_cancellation_never_sends(setup):
    world, c, planner, journal = setup
    stop = Event()
    checks = []
    original = world.check

    def check(*args):
        original(*args)
        checks.append(1)
        if len(checks) == 3:
            stop.set()

    world.check = check
    result = planner.run(
        planner.plan(APP, 0), ("Demo",), world, W, "x", journal, stop, approved=True, task=uid(), obj=uid()
    )
    assert world.edits == 0 and result.status != "verified"


@pytest.mark.parametrize("fail", ["set", "invoke"])
def test_shared_journal_pending_when_independent_readback_fails(setup, fail):
    world, c, planner, journal = setup
    world.wait = 0
    real = world.read
    seen = []

    def read(*args, **kw):
        if world.calls:
            seen.append(1)
        if (fail == "set" and world.edits) or len(seen) > 1:
            raise Refused("readback lost")
        return real(*args, **kw)

    world.read = read
    outcome = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    assert outcome.status == "unknown"
    assert journal.pending(W) and journal.pending(W)[1] == fail


@pytest.mark.parametrize("read_index", [1, 2])
def test_new_frame_does_not_refresh_old_uia_after_invoke(setup, read_index):
    world, _, planner, journal = setup
    world.wait = 0
    real = world.read
    reads = 0

    def read(*args, **kw):
        nonlocal reads
        snap = real(*args, **kw)
        if world.calls:
            reads += 1
            if reads == read_index:
                return replace(snap, uia_capture=(snap.frame.seq - 1, snap.frame.taken - 1))
        return snap

    world.read = read
    outcome = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    assert world.calls == 1 and reads == read_index
    assert outcome.status != "verified" and journal.pending(W)


def test_final_independent_read_cannot_certify_an_obsolete_ready(setup):
    world, c, planner, journal = setup
    world.wait = 0
    real = world.read
    seen = []

    def read(*args, **kw):
        snap = real(*args, **kw)
        if world.calls:
            seen.append(1)
            if len(seen) == 2:
                world.state = "invalid"
        return snap

    world.read = read
    outcome = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid())
    assert outcome.status != "verified" and journal.pending(W)


def test_recording_stop_failure_cannot_change_verified_business_effect(setup):
    world, c, planner, journal = setup
    world.wait = 0
    with patch.object(TraceStore, "finish", side_effect=OSError):
        result = run(planner, planner.plan(APP, 0), world, journal, approved=True, task=uid(), obj=uid(), record=True)
    assert result.status == "verified"
    assert "recording_gap" in {n["reason"] for n in planner.effects.recent()[0]["notes"]}


def test_approved_plan_cannot_change_journals_while_waiting(setup, tmp_path):
    from shutil import copyfile

    world, c, planner, journal = setup
    plan = planner.plan(APP, 0)
    task, obj = uid(), uid()
    planner.effects.begin(task, obj, APP.key, None, now=now())
    planner.effects.reserve(task, "invoke", 0)
    planner.effects.finish(task, "unknown", reason="unknown")
    other = tmp_path / "other"
    other.mkdir()
    Release(other)
    Planner(other)
    copyfile(other / "effects.sqlite", tmp_path / "effects.sqlite")
    with pytest.raises((ValueError, Refused)):
        run(planner, plan, world, journal, approved=True, task=task, obj=obj)
    assert not world.edits and not world.calls


def test_planning_uses_one_consistent_catalog_snapshot(setup):
    world, c, planner, journal = setup
    winner = publish(c, "program")
    publish(c, "guard")
    with patch.object(planner.catalog, "_open", wraps=planner.catalog._open) as opened:
        assert planner.plan(APP, 0).program == winner
    assert opened.call_count == 1
