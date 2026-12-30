from types import SimpleNamespace

import pytest

if __package__:
    from . import agent
    from .test_occlusion import rectangle, scene
else:
    import agent
    from test_occlusion import rectangle, scene


def sample(seq, objects):
    return dict(
        phase="change",
        stream="local",
        epoch=3,
        seq=seq,
        objects=objects,
        ms=seq * 60,
        expires_ms=seq * 60 + 140,
        reset=None,
    )


def row(ident=3, label="Garden"):
    return dict(id=ident, text=label, label="", box=rectangle(), status="moved", since=1)


@pytest.fixture
def started(monkeypatch):
    monkeypatch.setattr(agent, "now", lambda: 125)
    statement = SimpleNamespace(text="Find Garden", id=1, end_ms=51, final=True)
    speech = SimpleNamespace(ready=True, sentences=[statement], current=statement, revision=3)
    c = agent.Controller("Find and hold the requested target.", None, None, speech)
    c.gesture = dict(targets=("Garden", "Desk"), avoid=("Door",), release=("stop",))
    c.tracking_choices[("speech", "Garden", "Find Garden")] = dict(selection="follow", review=False)
    c.latest = sample(1, [row()])
    command = c._follow_request(c.latest, scene())
    assert command["op"] == "follow" and not c.follow
    c.receipt(command, sent=True)
    yield c
    c.close()


def test_partial_cover_uses_visible_perimeter(started, monkeypatch):
    assert started._continue(sample(2, []), scene(122, covered=True)) == [agent.center(rectangle(122))]
    monkeypatch.setattr(agent, "now", lambda: 185)
    assert started._continue(sample(3, []), scene(135, covered=True)) == [agent.center(rectangle(135))]


def test_only_established_hold_may_offset_and_trace_current_point(started, monkeypatch):
    history = []
    started.log = lambda **row: history.append(row)
    action = started.follow[0]
    assert action["points"] == [agent.center(rectangle())]
    for seq, x in enumerate((122, 134, 146), 2):
        monkeypatch.setattr(agent, "now", lambda seq=seq: seq * 60 + 5)
        frame = dict(
            sample(seq, []), width=400, height=260, regions=[dict(box=rectangle(x)), dict(box=[6, 22, 98, 68])]
        )
        actual = started._continue(frame, scene(x, covered=True))
        px, py = agent.center(rectangle(x))
        assert actual == [(px + (6 if seq == 4 else 0), py)]
    last = history[-1]
    assert last["event"] == "perimeter" and tuple(last["center"]) == (px, py)
    assert tuple(last["point"]) == actual[0]
    # The old velocity cannot replace an unavailable current measurement.
    seq = 5
    missing = scene()
    missing[:] = 0
    assert isinstance(started._continue(dict(frame, seq=seq, ms=300, expires_ms=400), missing), str)


@pytest.mark.parametrize(
    "case", ["stale", "onset", "revision", "release", "gap", "wrong", "duplicate", "replaced", "absent"]
)
def test_visual_match_does_not_override_conflicting_evidence(started, case):
    frame = sample(2, [])
    image = scene(122, covered=True)
    if case == "stale":
        frame["expires_ms"] = 121
    elif case == "onset":
        started.speech.ready = False
    elif case == "revision":
        started.speech.revision += 1
    elif case == "release":
        started.speech.sentences[0].text = "stop"
    elif case == "gap":
        frame["epoch"] += 1
    elif case == "wrong":
        frame["objects"] = [row(label="Door")]
    elif case == "duplicate":
        frame["objects"] = [row(7)]
    elif case == "replaced":
        started.speech.sentences[0].text = "Find Desk"
    elif case == "absent":
        image[:] = 0
    assert isinstance(started._continue(frame, image), str)


def test_direction_from_screen_must_remain_visible():
    cue = dict(id=2, text="Find Garden", box=[1, 2, 90, 15], status="tracked")
    match = dict(source="screen", evidence=cue["text"], label="Garden", target=3)
    plan = dict(targets=("Garden",), release=(), avoid=())
    assert agent.occluded_request(sample(2, [cue]), plan, match, rectangle(), "")
    assert not agent.occluded_request(sample(2, []), plan, match, rectangle(), "")
    assert not agent.occluded_request(sample(2, [{**cue, "box": rectangle()}]), plan, match, rectangle(), "")


def test_key_legend_is_not_a_trigger():
    binding = dict(key="9", meaning="press 9 on impact", visible="9", heard="")
    assert not agent.cue_options([binding], sample(1, [row(label="9")]), None)


def test_rejected_options_do_not_reach_decider():
    items = [
        dict(id="a", op="click", description="Click New", target=3),
        dict(id="b", op="observe", description="Wait"),
    ]
    response = agent.choose(SimpleNamespace(suggest=lambda *_: items), None, "Click New", sample(1, [row()]), [])
    assert response["skip"] == "no_candidate"
    assert response["rejected"] == [dict(id="a", reason="description_mismatch")]


@pytest.mark.parametrize(
    "message", ["Do not find Garden", "Garden or Desk", "If needed find Garden", "Please let go", "", "unclear"]
)
def test_veto_survives_revision_release_and_expiry_of_the_spoken_request(started, message):
    if __package__:
        from .speech_context import SpeechContext
    else:
        from speech_context import SpeechContext

    c = started
    c.speech = SpeechContext()
    event = dict(kind="final", text=message, utterance_id=7, revision=1, t0_ms=65, end_ms=111)
    command = c.tick(scene(), 120, [event])
    assert command["op"] == "release"
    c.receipt(command, sent=True)
    cue = dict(id=2, text="Find Garden", box=[1, 2, 90, 15], status="tracked")
    state = sample(110, [cue, row()])
    assert c._locate(state) is None and c.cancelled
    c.speech.update([dict(event, text="Find Garden", utterance_id=8, t0_ms=6400, end_ms=6590)])
    match = c._locate(state)
    assert match and match["source"] == "speech" and not c.cancelled


def test_ambiguous_voice_blocks_a_still_visible_binding_without_a_new_revision(started):
    started.speech.current.text = "Ignore Garden please"
    assert isinstance(started._continue(sample(2, [row()]), scene()), str)
    assert started.cancelled
