"""Protocol tests only. No models, real desktop input or VM."""

from dataclasses import replace
from hashlib import sha256

import pytest

from test_verified_adapter import Fake, CARD, CLICK, DONE, WAIT, PNG
from verified_adapter import _png, episode

from benchmarks.procedural_memory.pilot.guest import GuestPolicy, Pick
from benchmarks.procedural_memory.pilot.receipts import _steps, verify_guest_events
from procedural_memory.dispatch_advisor import DispatchAdvisor, HostFacts, Shelf
from procedural_memory.induction import Rule


def uid(i):
    return f"{i:032x}"


CLEAN = _png({"screenshot": PNG})
PIXELS = sha256(CLEAN).hexdigest()[:32]
FACTS = HostFacts(
    uid(1),
    uid(2),
    uid(3),
    uid(4),
    PIXELS,
    uid(5),
    uid(6),
    "valid",
    frozenset({"invoke", "open"}),
    True,
    True,
    True,
    True,
    True,
    True,
)
GUARD = Rule(uid(1), "guard", "checking", "wait", "valid", (uid(7), uid(8)), uid(2), uid(5), uid(6), uid(9), uid(10))
STEP = Rule(uid(1), "step", "valid", "invoke", "confirmed", (uid(7), uid(8)), uid(2), uid(5), uid(6), uid(9), uid(10))


def advisor(mode):
    rules = (GUARD, STEP)
    return DispatchAdvisor(mode, Shelf(rules, frozenset((r.id, r.version) for r in rules)))


def bind(seq, png):
    return replace(FACTS, state="checking" if seq <= 2 else "valid")


def options(**kw):
    return (
        dict(
            refresh=lambda _: FACTS,
            authorize=lambda f, a: "invoke" if a == CLICK else None,
            reserve=lambda f, a, op: uid(50),
            readback=lambda i, p: "ok",
            correction=lambda seq: False,
        )
        | kw
    )


def run(bridge, env):
    return bridge.run(episode, env, CARD, sleep=lambda _: None)


def test_same_pixels_new_revision_guard_and_explicit_adoption():
    env = Fake()
    calls = []

    def choose(prompt, png, history, hint):
        assert prompt == CARD["instruction"] and png == CLEAN
        calls.append(hint)
        if history == [WAIT, WAIT]:
            return Pick(CLICK, "adopted")
        assert history == [WAIT, WAIT, CLICK]
        return Pick(DONE, "rejected")

    bridge = GuestPolicy(advisor("joint"), choose, bind, **options())
    row = run(bridge, env)
    assert row["status"] == "scored" and env.controller.calls == 1
    assert env.actions[0:2] == ["WAIT", "WAIT"]
    assert calls == ["invoke -> confirmed"] * 2
    assert bridge.pending is None
    assert bridge.readbacks == [[uid(50), PIXELS, "click", FACTS.binding, STEP.version, "confirmed", "ok"]]
    assert bridge.decisions[0]["blocked"] == [GUARD.version]
    assert len(bridge.decisions[2]["queries"]) == 2
    assert "hidden-data" not in str(bridge.events)
    verify_guest_events({"decisions": bridge.decisions}, {"first_frame": PIXELS, "guest_events": bridge.events})
    with pytest.raises(ValueError):
        run(bridge, Fake())


def test_shadow_does_not_alter_policy_or_arm():
    env = Fake()

    def choose(prompt, png, history, hint):
        assert hint == ""
        return Pick(CLICK if not history else DONE)

    bridge = GuestPolicy(advisor("shadow"), choose, bind, **options(refresh=lambda i: bind(i, PNG)))
    assert run(bridge, env)["status"] == "scored"
    assert env.controller.calls == 1 and bridge.decisions[0]["blocked"] == []
    assert bridge.decisions[0]["choice"] == "none" and bridge.decisions[0]["queries"]


@pytest.mark.parametrize(
    "kwargs",
    [
        {},
        options(refresh=lambda _: replace(FACTS, authorized=False)),
        options(refresh=lambda _: replace(FACTS, binding=uid(10))),
        options(refresh=lambda _: replace(FACTS, frame=uid(1))),
        options(authorize=lambda *_: "open"),
        options(reserve=lambda *_: None),
    ],
)
def test_default_closed_and_revalidated_at_send(kwargs):
    env = Fake()
    b = GuestPolicy(advisor("joint"), lambda *_: Pick(CLICK, "adopted"), lambda *_: FACTS, **kwargs)
    assert run(b, env)["reward"] is None
    assert env.controller.calls == 0 and "evaluate" not in env.calls


@pytest.mark.parametrize("behavior", ["normal", "missing", "bad_frame"])
def test_unresolved_write_prevents_second_step_and_scoring(behavior):
    env = Fake()
    env.behavior = behavior
    b = GuestPolicy(
        DispatchAdvisor(), lambda *_: Pick(CLICK), lambda *_: FACTS, **options(readback=lambda *_: "unknown")
    )
    assert run(b, env)["reward"] is None
    assert env.controller.calls == 1 and "evaluate" not in env.calls and b.pending == uid(50)
    assert b.events[-1]["stage"] == "pending"


def test_replay_of_confirmed_effect_is_blocked():
    env = Fake()
    actions = iter([CLICK, WAIT, CLICK, DONE])
    b = GuestPolicy(DispatchAdvisor(), lambda *_: Pick(next(actions)), lambda *_: FACTS, **options())
    assert run(b, env)["reward"] is None
    assert env.controller.calls == 1 and "evaluate" not in env.calls


def test_withdrawal_during_policy_or_unknown_choice():
    for choice in ("none", "adopted"):
        env = Fake()
        a = advisor("joint")

        def choose(*_, advisor=a, selected=choice):
            if selected == "adopted":
                advisor.shelf.withdraw(uid(8))
            return Pick(CLICK, selected)

        b = GuestPolicy(a, choose, lambda *_: FACTS, **options())
        assert run(b, env)["reward"] is None
        assert env.controller.calls == 0


def test_pending_guard_never_becomes_infeasible():
    env = Fake()
    b = GuestPolicy(
        advisor("joint"),
        lambda *_: Pick({"action": "infeasible"}),
        lambda seq, png: replace(FACTS, state="checking" if seq == 1 else "invalid"),
    )
    assert run(b, env)["reward"] is None and env.actions == ["WAIT"]


def test_rejected_suggestion_does_not_claim_original_input():
    env = Fake()
    actions = iter([CLICK, DONE])
    b = GuestPolicy(advisor("joint"), lambda *_: Pick(next(actions), "rejected"), lambda *_: FACTS, **options())
    assert run(b, env)["status"] == "scored"
    assert env.controller.calls == 1 and b.readbacks[0][4] is None
    assert [d["choice"] for d in b.decisions] == ["rejected", "rejected"]


def test_correction_absence_cannot_become_first_attempt_evidence():
    b = GuestPolicy(DispatchAdvisor(), lambda *_: Pick(DONE), lambda *_: FACTS)
    assert run(b, Fake())["status"] == "scored"
    assert b.decisions[0]["rework"] is None
    with pytest.raises(ValueError, match="correction evidence"):
        _steps({"decisions": b.decisions}, {"initial": PIXELS}, {}, {"steps": 30})


def test_readback_is_required_at_step_cap():
    env = Fake()
    actions = iter([WAIT] * 29 + [CLICK])
    b = GuestPolicy(
        DispatchAdvisor(), lambda *_: Pick(next(actions)), lambda *_: FACTS, **options(readback=lambda *_: "unknown")
    )
    row = run(b, env)
    assert row["steps"] == 30 and row["reward"] is None
    assert b.pending == uid(50) and env.controller.calls == 1 and "evaluate" not in env.calls


@pytest.mark.parametrize("when", ["authorize", "reserve"])
def test_withdrawal_while_dispatch_is_being_authorized(when):
    env = Fake()
    a = advisor("joint")

    def hook(*_):
        a.shelf.withdraw(uid(8))
        return "invoke" if when == "authorize" else uid(50)

    b = GuestPolicy(a, lambda *_: Pick(CLICK, "adopted"), lambda *_: FACTS, **options(**{when: hook}))
    assert run(b, env)["reward"] is None
    assert env.controller.calls == 0
    assert b.pending == (uid(50) if when == "reserve" else None)


def test_pure_guard_wait_costs_and_claimed_adoption():
    from benchmarks.procedural_memory.pilot import receipts
    from benchmarks.procedural_memory.pilot.plan import digest, schedule

    b = GuestPolicy(
        advisor("joint"),
        lambda *_: pytest.fail("unexpected model"),
        lambda *_: replace(FACTS, state="checking"),
        **options(),
    )
    row = run(b, Fake())
    assert row["status"] == "scored" and row["steps"] == 30
    t = next(x for x in schedule(uid(500)) if x.arm == "D")
    versions = {
        GUARD.version: dict(kind="guard", bytes=20, id=GUARD.id),
        STEP.version: dict(kind="step", bytes=50, id=STEP.id),
    }
    trace = dict(trial=t.key, arm=t.arm, decisions=b.decisions, calls=0, tokens=0, elapsed_ms=80_001)
    cfg = dict(steps=30, timeout_ms=90_000, max_hint_bytes=64)
    h = dict(
        trial=t.key,
        ordinal=t.ordinal,
        reset=uid(15),
        initial=uid(16),
        first_frame=PIXELS,
        final=PIXELS,
        config=digest(cfg),
        opened=digest(versions),
        cache=[],
        audited=True,
        cleanup=True,
        serious=False,
        status=row["status"],
        reward=row["reward"],
        corrected=False,
        steps=30,
        inputs=[],
        readbacks=[],
        guest_events=b.events,
        failure="timing",
        trace=digest(trace),
    )
    result, _ = receipts._one(t, trace, h, cfg, versions)
    assert result["calls"] == 0 and result["guard_triggered"] == 30
    trace.update(calls=1, tokens=1)
    h["trace"] = digest(trace)
    with pytest.raises(ValueError, match="autonomous waiting"):
        receipts._one(t, trace, h, cfg, versions)
    b.decisions[-1].update(action="done", choice="adopted")
    with pytest.raises(ValueError, match="no guest input"):
        verify_guest_events(trace, h)
