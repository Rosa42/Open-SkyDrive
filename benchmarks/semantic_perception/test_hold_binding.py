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
