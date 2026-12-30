"""An independently observed next value can be encoded, never armed by the first write."""

from types import SimpleNamespace
import pytest

if __package__:
    from . import agent
    from .action_trace import Transport
    from .test_anticipation import Model
    from .test_field_projection_memory import example, step
else:
    import agent
    from action_trace import Transport
    from test_anticipation import Model
    from test_field_projection_memory import example, step


@pytest.fixture
def prepared(monkeypatch):
    form, voice = example()
    step(form, voice, 3)
    first = step(form, voice, 4)
    clock = SimpleNamespace(ms=780)
    monkeypatch.setattr(agent, "now", lambda: clock.ms)
    c = agent.Controller("", None, Model(), voice, speculate=True)
    try:
        c.latest = dict(stream="local", epoch=2, seq=4, ms=700, expires_ms=850)
        c._begin_frame(c.latest)
        c.fields = form
        form.observe = lambda *a: first
        assert not c._fields(None, c.latest, None)
        c.jobs["field"][0].result(timeout=2)
        command = c._fields(None, c.latest, None)
        Transport().propose(c, command)
        yield c, command, clock
    finally:
        c.close()


def test_reserve_during_typing_preserves_time_and_rechecks_after_gap(prepared):
    c, command, clock = prepared
    assert c.reserve_visible(command)
    assert c.decider.ready.wait(2)
    assert not c.fields.sent and len(c.decider.selected) == 1
    fact = c.memory.recall("field", c.fields.version, ("Ash", "Size"))
    assert fact.value == "56" and fact.captured_ms == 700
    assert "Ash" in c.decider.prepared[0][0]
    assert not c.reserve_visible(command)
    clock.ms = 1100
    c.receipt(command, sent=True)
    assert len(c.fields.sent) == 1 and not c.fields.sent.intersection(c.fields.verified)
    assert len(c.decider.prepared) == 1
    c._begin_frame(dict(c.latest, epoch=3, reset="time_gap", seq=5, ms=1100, expires_ms=1250))
    assert not c.field_choices and not c.memory.recall("field", c.fields.version, ("Ash", "Size"))
    assert len(c.decider.selected) == 1


def test_denial_retires_only_own_reservation(prepared):
    c, command, clock = prepared
    version = c.fields.version
    earlier = c.memory.observe("field", version, ("Oak", "Size"), "8")
    assert c.reserve_visible(command)
    clock.ms = 855
    c.receipt(command, sent=False)
    assert not c.fields.sent
    assert c.memory.recall("field", version, ("Oak", "Size")) is earlier
    assert not c.memory.recall("field", version, ("Ash", "Size"))
    assert not c.memory._ticket


@pytest.mark.parametrize("failure", ["speech_changed", "expired", "disabled"])
def test_preparation_never_gets_past_final_dispatch_veto(prepared, monkeypatch, failure):
    import run_local

    c, cmd, clock = prepared
    original = c.reserve_visible

    def submit(command):
        assert original(command)
        if failure == "expired":
            clock.ms += 80

    c.reserve_visible = submit
    monkeypatch.setattr(run_local, "now", lambda: clock.ms)
    audio = SimpleNamespace(poll=lambda: [dict(kind="onset")] if failure == "speech_changed" else [])
    guard = run_local.DispatchGuard(audio, enabled=True, visible_copy=failure != "disabled")
    if failure == "disabled":
        assert guard.check(c, cmd) == clock.ms
        assert not c.memory.stats["reserved"]
    else:
        with pytest.raises(ValueError, match=failure):
            guard.check(c, cmd)
        assert c.memory.stats["reserved"] == 1
    c.receipt(cmd, sent=False)
    assert not c.fields.sent and not c.memory._ticket


@pytest.mark.parametrize("fault", ["conflict", "missing", "stamp", "target", "review", "slot", "changed",
                                   "voice", "revision", "old", "late", "tight", "busy", "different"])
def test_no_extra_request_without_matching_current_grant(prepared, fault):
    c, cmd, clock = prepared
    current, second = c.fields.forecast
    grant = c.proposed["grant"]
    if fault == "conflict":
        c.proposed = None
    elif fault == "missing":
        c.fields.forecast = None
    elif fault == "stamp":
        c.fields.forecast_stamp = None
    elif fault == "target":
        current["value"] = "67"
    elif fault == "review":
        grant["review"] = True
    elif fault == "slot":
        cmd["source"] = "allocation"
    elif fault == "changed":
        cmd["row"] = "Oak"
    elif fault == "voice":
        second["voice"] += 1
    elif fault == "revision":
        c.speech.update([dict(kind="onset", end_ms=760, utterance_id=2, revision=1)])
    elif fault == "old":
        c.fields.version += 1
    elif fault == "late":
        clock.ms = 851
    elif fault == "tight":
        clock.ms = 849
    elif fault == "busy":
        assert c.memory.anticipate("edit", 1, "doc", "mode", "title", {"a": "test", "b": "wait"})
    elif fault == "different":
        second["column"] = "Price"
    assert not c.reserve_visible(cmd)
    c.receipt(cmd, sent=False)
    assert not c.memory.recall("field", c.fields.version, ("Ash", "Size"))
    if fault == "busy":
        assert c.memory._ticket.fact.subject == "doc"
    else:
        assert not c.decider.prepared
