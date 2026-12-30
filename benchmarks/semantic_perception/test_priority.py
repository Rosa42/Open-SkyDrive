"""Revisions can precompute choices. Only a completed, currently grounded request can use one."""

from types import SimpleNamespace

import pytest

if __package__:
    from . import agent
    from .speech_context import SpeechContext
    from .test_hold_binding import sample, row, scene
else:
    import agent
    from speech_context import SpeechContext
    from test_hold_binding import sample, row, scene


def event(kind, text="", uid=1, revision=1, end=51):
    return dict(kind=kind, text=text, utterance_id=uid, revision=revision, end_ms=end, t0_ms=end - 5)


@pytest.fixture
def control(monkeypatch):
    monkeypatch.setattr(agent, "now", lambda: 125)
    choices = []

    def choose(prompt, menu):
        choices.append((prompt, menu))
        return SimpleNamespace(
            route="zeroshot", confidence=0.88, choice=next(iter(menu)), needs_review=False, latency_ms=2
        )

    c = agent.Controller(
        "Press N immediately when asked to close.", None, SimpleNamespace(choose=choose), SpeechContext()
    )
    c.bindings = [dict(visible="Close", key="n", heard="Bo close", meaning=c.instructions, exclusions=["do not close"])]
    c.gesture = dict(
        gesture="Hold and follow the request", targets=("Garden", "Desk"), avoid=("Door",), release=("stop",)
    )
    c.latest = sample(1, [row(label="Close")])
    yield c, choices
    c.close()


def preview(c):
    c.speech.update([event("partial", "Bo close")])
    assert c._shortcut(c.latest, None) is None and c.proposed is None
    c.jobs["cue"][0].result()


@pytest.mark.parametrize("route", ["cue", "hold", "recall"])
def test_a_silent_endpoint_cannot_reopen_an_old_command(control, route):
    c, _ = control
    preview(c)
    c.speech.update([event("final", "Bo close", revision=2), event("final", uid=2, end=58)])
    assert c.speech.ready and c.speech.text == ["Bo close"]
    if route == "cue":
        assert c._shortcut(c.latest, None) is None and c.proposed is None
    elif route == "hold":
        assert c._request(c.latest) == ""
    else:
        assert c._recall(None, c.latest) == (False, None) and "reference" not in c.jobs


@pytest.mark.parametrize("case", ["empty", "expired", "fresh"])
def test_general_planner_only_receives_current_speech(control, monkeypatch, case):
    c, _ = control
    c.gesture, c.bindings = None, []
    c.speech.update([event("final", "First"), event("final", "" if case == "empty" else "Second", uid=2, end=58)])
    c.resolved = {1: None, 2: None}
    monkeypatch.setattr(c.visual_history, "update", lambda *args: None)
    state = dict(sample(2, []), width=220, height=180, events=[], ms=6100 if case == "expired" else 120)
    monkeypatch.setattr(c.stream, "feed", lambda *args: state)
    monkeypatch.setattr(agent, "choose", lambda p, d, i, obs, h: obs)
    assert not c.tick(scene(), state["ms"], [])
    assert c.jobs["plan"][0].result()["speech"] == (["Second"] if case == "fresh" else [])


def test_general_plan_rechecks_expiry_at_dispatch(control, monkeypatch):
    c, _ = control
    c.gesture, c.bindings = None, []
    c.speech.update([event("final", "Open")])
    c.resolved = {1: None}
    monkeypatch.setattr(c.visual_history, "update", lambda *args: None)
    state = dict(sample(2, []), width=220, height=180, events=[], ms=6000, expires_ms=6160)
    monkeypatch.setattr(c.stream, "feed", lambda *args: state)
    monkeypatch.setattr(agent, "choose", lambda *args: dict(action=dict(op="click")))
    entries = []
    c.log = lambda **kw: entries.append(kw)
    assert not c.tick(scene(), state["ms"], [])
    c.jobs["plan"][0].result()
    monkeypatch.setattr(agent, "now", lambda: 6051)
    assert not c.tick(scene(), state["ms"], [])
    assert entries[-1] == dict(event="rejected", reason="changed_or_expired_request")


def test_disabled_group_vetoes_even_a_cached_confirmed_choice(control):
    c, choices = control
    calls = []
    c.shortcut_guard = SimpleNamespace(
        observe=lambda image, state, bindings: calls.append(state["seq"]), veto=lambda key: key == "n"
    )
    preview(c)
    c.speech.update([event("final", "Bo close", revision=2)])
    c.latest = sample(2, [row(17, "Close")])
    assert c._shortcut(c.latest, None) is None and c.proposed is None
    assert c.cue_wait == "group_disabled" and calls == [1, 2] and len(choices) == 1


def test_confirmed_urgent_action_preempts_bare_onset_only_once(control):
    c, choices = control
    preview(c)
    c.speech.update([event("final", "Bo close", revision=2), event("onset", uid=2, end=58)])
    assert not c.speech.ready
    c.latest = sample(2, [row(17, "Close")])
    command = c._shortcut(c.latest, None)
    assert command["value"] == "n" and command["evidence"] == 17
    assert c.proposed["cue"] == ("n", 1)
    c.receipt(command, sent=True)
    assert not c._shortcut(c.latest, None)
    assert len(choices) == 1


@pytest.mark.parametrize(
    "case", ["cancel", "other_words", "missing", "ambiguous", "reset", "not_urgent", "gap", "stale"]
)
def test_preemption_does_not_overrule_more_evidence(control, case):
    c, _ = control
    if case == "not_urgent":
        c.bindings[0]["meaning"] = "Close panel."
    preview(c)
    events = [event("final", "Bo close", revision=2), event("onset", uid=2, end=59)]
    if case in ("cancel", "other_words"):
        events.append(event("partial", "Cancel" if case == "cancel" else "Bo", uid=2, revision=2, end=63))
    if case == "gap":
        events.append(dict(kind="gap"))
    c.speech.update(events)
    c.latest = sample(2, [row(label="Close")])
    if case == "missing":
        c.latest["objects"].clear()
    if case == "ambiguous":
        c.latest["objects"].append(row(7, "Close"))
    if case == "reset":
        c.latest["reset"] = "gap"
    if case == "stale":
        c.latest["ms"] = 500
    assert not c._shortcut(c.latest, None) and c.proposed is None


def test_new_speech_cannot_silently_resume_background_cycle(control):
    c, _ = control
    c.speech.update([event("final", "Bo close"), event("partial", "Other words", uid=2, end=58)])
    assert c._shortcut(c.latest, None) is None
    assert c.cue_wait == "confirmed_request_pending"


@pytest.mark.parametrize("change", ["same", "replace", "stop", "lost", "duplicate"])
def test_follow_preview_has_no_coordinates_and_checks_final_target(control, change):
    c, choices = control
    c.speech.update([event("partial", "Find Garden")])
    assert not c._follow_request(sample(1, [row()]), scene()) and not c.proposed
    c.jobs["tracking"][0].result()
    assert not c._follow_request(sample(1, [row()]), scene()) and not c.proposed
    text = {"replace": "Find Desk", "stop": "stop"}.get(change, "Find Garden")
    c.speech.update([event("final", text, revision=2)])
    objects = [] if change == "lost" else [row(8)]
    if change == "duplicate":
        objects.append(row(9))
    command = c._follow_request(sample(2, objects), scene())
    if change == "same":
        assert command["target"] == 8 and command["op"] == "follow" and len(choices) == 1
    else:
        assert not command and not c.proposed
