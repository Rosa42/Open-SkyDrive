import numpy as np
import pytest

if __package__:
    from . import visual_alignment as aim
    from .speech_context import SpeechContext
else:
    import visual_alignment as aim
    from speech_context import SpeechContext


_PROMPT = "Drag inside the side panel. Aim at the marker. Watch the reticle. "


def _observer(monkeypatch, condition=""):
    from freefall.perception import reticles, viewports

    log, speech = [], SpeechContext()
    plan = aim.extract(_PROMPT + condition)
    actor = aim.Alignment(plan, dict(selection="align", review=False), lambda **r: log.append(r))
    image = np.zeros((160, 320, 3), np.uint8)
    track = dict(center=[141, 70], box=[131, 60, 151, 80], velocity=[30, 0], samples=4, confidence=0.94, id=7)
    data = dict(reset=False, tracks=[track])
    anchors = [dict(center=[52, 52], box=[47, 47, 57, 57], confidence=0.94)]
    layout = dict(ambiguous=False, views=[dict(title="Side panel", labels=[], box=[20, 15, 260, 148])])
    monkeypatch.setattr(viewports, "analyze_views", lambda *_: layout)
    monkeypatch.setattr(reticles, "detect", lambda _: anchors)
    monkeypatch.setattr(actor.motion, "feed", lambda *a, **kw: data)

    def step(n, **updates):
        state = dict(epoch=1, seq=n, ms=100 * n, phase="quiet", reset=None)
        state.update(updates)
        return actor.observe(image, state, lambda: state["ms"] + 10, speech=speech)

    return actor, step, speech, data, anchors, log


def _speak(speech, n, text, kind="final"):
    speech.update([dict(kind=kind, utterance_id=n, revision=speech.revision + 1, text=text, t0_ms=50, end_ms=60)])


def test_quoted_pause_is_extracted_from_the_supplied_instruction_and_stays_pending(monkeypatch):
    actor, step, speech, _, _, log = _observer(monkeypatch, "On “Blue ribbon”, wait for the revised assignment.")
    _speak(speech, 1, "The ribbon is blue.")
    assert step(1)
    _speak(speech, 2, "Blue ribbon!", kind="partial")
    assert not step(2)
    _speak(speech, 2, "Blue ribbon!")
    assert not step(3)
    for n in range(4, 10):
        _speak(speech, n, "Unrelated comment")
        assert not step(n)
    assert not step(10, reset="time_gap")
    assert not step(11, epoch=2)
    assert any(r.get("reason") == "wait_unverified" for r in log)


def test_unclear_condition_blocks_from_the_outset(monkeypatch):
    _, step, _, _, _, _ = _observer(monkeypatch, "Wait until the revised assignment has been confirmed.")
    assert not step(1)


@pytest.mark.parametrize("kind,words", [("partial", "Wait"), ("onset", "")])
def test_incomplete_speech_never_grants_alignment_and_a_gap_cannot_confirm_it(monkeypatch, kind, words):
    _, step, speech, _, _, log = _observer(monkeypatch)
    _speak(speech, 1, words, kind=kind)
    assert not step(1)
    _speak(speech, 1, "", kind="gap")
    assert not step(2)
    assert any(r.get("reason") == "speech_interrupted" for r in log)


def test_a_nonconditional_final_can_end_only_the_temporary_speech_pause(monkeypatch):
    _, step, speech, _, _, _ = _observer(monkeypatch)
    _speak(speech, 1, "", kind="onset")
    assert not step(1)
    _speak(speech, 1, "Welcome back.")
    assert step(2)
    _speak(speech, 2, "Please wait for another sign.")
    assert not step(3)


def test_unqualified_spoken_stop_is_a_veto(monkeypatch):
    _, step, speech, _, _, _ = _observer(monkeypatch)
    _speak(speech, 1, "Stop.")
    assert not step(1)


def test_surface_evidence_cannot_substitute_for_a_missing_speech_channel(monkeypatch):
    actor, _, _, _, _, log = _observer(monkeypatch, 'Upon "New notice", wait for confirmation.')
    state = dict(seq=1, epoch=1, phase="quiet", ms=100)
    assert not actor.observe(None, state, lambda: 100)
    assert log[-1]["reason"] == "speech_unavailable"


def test_pending_feedback_takes_priority_over_another_drag_during_speech(monkeypatch):
    actor, step, speech, _, anchors, log = _observer(monkeypatch)
    actor.receipt(step(1))
    anchors[0]["center"][0] += 16
    _speak(speech, 1, "Wait!", kind="partial")
    assert not step(2)
    assert [r["delta"] for r in log if r["event"] == "aim_feedback"] == [[16, 0]]


def test_permission_for_alignment_never_expands_the_menu():
    from types import SimpleNamespace

    condition = "When two markers appear, wait for the first pulse"
    plan = aim.extract(_PROMPT + condition + ".")

    def choose(evidence, menu):
        assert condition in evidence
        assert set(menu) == {"align", "wait"}
        return SimpleNamespace(choice="wait", needs_review=False, confidence=0.9, route="local", latency_ms=0)

    reply = aim.decide(SimpleNamespace(choose=choose), plan)
    assert not aim.Alignment(plan, reply, lambda **kw: None).enabled


@pytest.mark.parametrize(
    "condition,spoken",
    [
        ("When two symbols arrive, wait for the flash and select the first one.", ""),
        ("", "Watch for a blink and select the one that blinked first."),
    ],
)
def test_single_track_after_competition_does_not_prove_the_required_order(monkeypatch, condition, spoken):
    _, step, speech, data, _, log = _observer(monkeypatch, condition)
    assert step(1)
    if spoken:
        _speak(speech, 1, spoken)
    else:
        data["tracks"].append(dict(data["tracks"][0], id=17, center=[97, 90]))
    assert not step(2)
    data["tracks"] = data["tracks"][:1]
    assert not step(3)
    assert any(r.get("reason") == "order_unverified" for r in log)


@pytest.mark.parametrize("delta,status", [(0, "insufficient"), (-6, "reverse"), (10, "response")])
def test_drag_feedback_is_measured_once_even_without_a_moving_target(monkeypatch, delta, status):
    actor, step, _, data, anchors, log = _observer(monkeypatch)
    sent = step(1)
    actor.receipt(sent)
    data["tracks"] = []
    anchors[0]["center"][0] += delta
    for n in range(2, 12):
        assert not step(n)
    feedback = [r for r in log if r["event"] == "aim_feedback"]
    assert len(feedback) == 1
    assert feedback[0]["source_seq"] == 1 and feedback[0]["seq"] == 2
    assert feedback[0]["delta"] == [delta, 0] and feedback[0]["status"] == status
    assert len([r for r in log if r["event"] == "aim_reject" and r["reason"] == "no_track"]) == 1


@pytest.mark.parametrize("fault", ["reset", "epoch", "missing", "ambiguous", "skipped"])
def test_no_invented_feedback_on_invalid_next_observation(monkeypatch, fault):
    actor, step, _, data, anchors, log = _observer(monkeypatch)
    actor.receipt(step(1))
    data["tracks"] = []
    if fault == "ambiguous":
        anchors.append(dict(anchors[0]))
    if fault == "missing":
        anchors.clear()
    assert not step(3 if fault == "skipped" else 2, reset=fault == "reset", epoch=2 if fault == "epoch" else 1)
    feedback = [r for r in log if r["event"] == "aim_feedback"]
    assert len(feedback) == 1 and feedback[0]["status"] == "unknown" and "delta" not in feedback[0]


def test_another_view_cannot_supply_drag_feedback_or_request_a_follow_up(monkeypatch):
    from freefall.perception import viewports

    actor, step, _, data, _, log = _observer(monkeypatch)
    actor.receipt(step(1))
    data["tracks"][0]["id"] += 1
    changed = dict(ambiguous=False, views=[dict(title="Side panel", labels=[], box=[28, 18, 268, 151])])
    monkeypatch.setattr(viewports, "analyze_views", lambda *_: changed)
    assert not step(2)
    assert [r["reason"] for r in log if r["event"] == "aim_feedback"] == ["different_view"]


def test_reappearing_view_cannot_bypass_unconfirmed_motion(monkeypatch):
    from freefall.perception import viewports

    actor, step, _, data, anchors, log = _observer(monkeypatch)
    actor.receipt(step(1))
    data["tracks"][0]["id"] += 1
    assert not step(2)
    with monkeypatch.context() as temp:
        temp.setattr(viewports, "analyze_views", lambda *_: dict(ambiguous=True, views=[]))
        assert not step(3)
    assert not step(4)
    assert any(row.get("reason") == "insufficient_response" for row in log)
    anchors[0]["center"][0] += 17
    assert step(5)


def test_quote_required():
    text = "Drag in the north or rear panel. Aim just ahead of the cursor. Look at the reticle."
    p = aim.extract(text)
    assert p["lead"] and p["views"] == ["north panel", "rear panel"]
    assert not aim.extract("Do not " + text)
    assert not aim.extract("Aim ahead of the cursor. Watch the reticle.")
    assert not aim.extract("Drag inside the center panel. Aim ahead of the cursor.")
    assert not aim.extract("Drag in the game panel. Never point at the reticle.")


def test_no_positional_fallback():
    plan = dict(views=["Rear panel"])
    view = dict(title="Rear panel / drag", labels=[])
    assert aim.select_view(dict(views=[view], ambiguous=False), plan) == view
    assert not aim.select_view(dict(views=[view, view], ambiguous=False), plan)
    assert not aim.select_view(dict(views=[view], ambiguous=True), plan)
    assert not aim.select_view(dict(views=[dict(title="Rear display", labels=[])], ambiguous=False), plan)


def test_next_drag_requires_actual_reticle_response_and_no_rival_motion():
    records = []
    a = aim.Alignment({}, dict(selection="align", review=False), lambda **e: records.append(e))
    data = dict(
        token=(2, 8),
        points=[[88, 71], [130, 71]],
        area=[115, 61, 135, 81],
        velocity=[30, 0],
        ms=400,
        view=(20, 20, 320, 240),
    )
    a.receipt(data)

    def repeat(origin, target, ms=800):
        return a.ready(dict(data, token=(2, 9), points=[origin, target], ms=ms))

    assert not repeat([88, 71], [144, 71])
    assert not repeat([87, 56], [144, 71])
    assert not repeat([98, 71], [42, 71])
    assert repeat([98, 71], [144, 71])
    assert not repeat([98, 71], [42, 71])
    assert not repeat([88, 71], [144, 71], ms=1400)
    assert not a.ready(dict(data, token=(3, 9), points=[[105, 71], [144, 71]], ms=800))


@pytest.mark.parametrize("velocity", [[55.0, 0.0], [-28.0, 0.0], [0.0, 34.0], [0.0, -33.0]])
def test_bounded_lead_and_competition(velocity):
    region = dict(box=[50, 30, 230, 180])
    anchor = dict(box=[81, 64, 95, 78], center=[88, 71], confidence=0.93)
    moving = dict(velocity=velocity, box=[125, 104, 145, 124], center=[135, 114], samples=4, id=8, confidence=0.8)

    def get(anchors, tracks, delay=60):
        return aim.displacement(region, anchors, tracks, True, delay)

    p = get([anchor], [moving])
    assert p["points"][0] == anchor["center"]
    assert sum((a - b) * v for a, b, v in zip(p["points"][1], moving["center"], velocity)) > 0
    assert not get([anchor, anchor], [moving])
    assert not get([anchor], [moving, moving])
    assert not get([anchor], [dict(moving, samples=2)])
    assert not get([anchor], [moving], 180)
    assert not get([anchor], [dict(moving, center=[15, 17])])
    assert not get([anchor], [dict(moving, velocity=[0, 0])])
    assert not get([anchor], [dict(moving, velocity=[1500, 0])])


@pytest.mark.parametrize(
    "condition",
    [
        'Upon "new instructions", wait for the next notice.',
        "When two arrive, wait for the first pulse.",
    ],
)
def test_gap_even_without_onset_cannot_clear_a_conditional_wait(monkeypatch, condition):
    _, step, speech, _, _, log = _observer(monkeypatch, condition)
    speech.update([dict(kind="gap")])
    assert speech.ready
    assert not step(1)
    _speak(speech, 1, "A fresh comment.")
    assert not step(2, epoch=2)
    assert log[-1]["reason"] == "speech_interrupted"


def _changes(monkeypatch, condition="", choice=None):
    import cv2 as cv
    from freefall.perception import viewports

    actor, _, speech, data, _, log = _observer(monkeypatch, condition)
    other = dict(title="Elsewhere", labels=[], box=[280, 40, 600, 220])
    allowed = dict(title="Side panel", labels=[], box=[20, 15, 260, 148])
    layout = dict(ambiguous=False, views=[allowed, other])
    monkeypatch.setattr(viewports, "analyze_views", lambda *_: layout)
    if choice:
        actor = aim.Alignment(actor.plan, choice, lambda **row: log.append(row))
        monkeypatch.setattr(actor.motion, "feed", lambda *a, **kw: data)

    def feed(n, *, rival=True, blink=False, reset_motion=False, **extra):
        data["reset"] = "global_motion" if reset_motion else None
        pic = np.full((250, 620, 3), 94, np.uint8)
        cv.circle(pic, (132 + 3 * n, 75), 11, (230, 16, 54), -1)
        cv.circle(pic, (350, 85 + 3 * n), 11, (23, 86, 201), -1)
        if rival or blink and n == 2:
            cv.circle(pic, (495, 110 - 3 * n), 12, (207, 36, 240), -1)
        st = dict(seq=n, stream="video", epoch=1, ms=n * 70, phase="quiet", reset=None)
        st.update(extra)
        return actor.observe(pic, st, lambda: st["ms"] + 10, speech)

    return feed, other, log


def test_competing_regions_in_another_view_only_veto_the_track(monkeypatch):
    feed, _, log = _changes(monkeypatch, "When two appear, wait for the first pulse.")
    feed(1)
    feed(2)
    assert not feed(3)
    assert any(r.get("reason") == "spatial_competition" for r in log)
    assert not feed(4, rival=False)
    assert log[-1]["reason"] == "order_unverified"


def test_camera_motion_does_not_create_a_permanent_order_veto(monkeypatch):
    feed, _, log = _changes(monkeypatch, "When two appear, wait for the first pulse.")
    feed(1)
    feed(2)
    assert not feed(3, reset_motion=True)
    assert log[-1]["reason"] == "motion_reset"
    feed(4, rival=False)
    assert all(item.get("reason") != "spatial_competition" for item in log)


@pytest.mark.parametrize(
    "event",
    ["single", "blink", "caption", "badge", "transient_caption", "different_title", "epoch", "stream", "gap", "missing"],
)
def test_duplicate_views_and_unrelated_changes_do_not_prove_competition(monkeypatch, event):
    feed, other, log = _changes(monkeypatch)
    if event in ("caption", "transient_caption"):
        other["labels"] = [dict(text="Elapsed time", box=[470, 70, 530, 140])]
    if event == "badge":
        other["badges"] = [[470, 70, 530, 140]]
    params = dict(rival=event not in ("single", "blink"), blink=event == "blink")
    feed(1, **params)
    feed(2, **params)
    if event == "different_title":
        other["title"] = "New viewport"
    if event == "transient_caption":
        other["labels"] = []
    override = dict(epoch=dict(epoch=2), stream=dict(stream="other"), gap=dict(ms=700))
    offer = feed(4 if event == "missing" else 3, **params, **override.get(event, {}))
    assert all(r.get("reason") != "spatial_competition" for r in log)
    if event not in ("epoch", "stream", "gap", "missing"):
        assert offer and offer["view"] == (20, 15, 260, 148)
        assert all(x < other["box"][0] for x, _ in offer["points"])


@pytest.mark.parametrize("choice", [dict(selection="align", review=True), dict(selection="wait", review=False)])
def test_new_observations_cannot_override_review_or_wait(monkeypatch, choice):
    feed, _, _ = _changes(monkeypatch, choice=choice)
    for n in range(1, 6):
        assert not feed(n, rival=False)
