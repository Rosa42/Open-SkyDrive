from types import SimpleNamespace
import cv2 as cv
import numpy as np
import pytest

from freefall.perception.semantic import SemanticStream

if __package__:
    from .agent import bind, cue_options, spoken_match, key_name
else:
    from agent import bind, cue_options, spoken_match, key_name


def blank():
    return np.zeros((120, 160, 3), np.uint8)


def test_moving_sample_uses_current_location_and_resets_on_gap():
    image = blank()
    image[15:32, 25:50] = 220
    boxes = [[25, 15, 50, 32], [80, 15, 105, 32]]
    stream = SemanticStream("v", detector=lambda _, limit: [dict(box=b) for b in boxes])
    state = stream.feed(image, 0)
    assert state["relations"][0]["offset"] == [55, 0]
    older = stream.sample(image)
    boxes[0] = [30, 15, 55, 32]
    later = np.roll(image, 5, axis=1)
    stream.feed(later, 25)
    assert stream.annotate(older, [dict(box=[25, 15, 50, 32], label="shape")], kind="label") == 1
    current = stream.feed(later, 50)
    assert current["objects"][0]["label"] == "shape"
    assert current["objects"][0]["box"] == boxes[0]
    assert current["objects"][0]["evidence"]["label"]["seq"] == 0
    fresh = stream.sample(later)
    assert stream.feed(later, 75, seq=4)["reset"] == "missing_frame"
    assert stream.annotate(fresh, [dict(box=boxes[0], label="late")], kind="label") == 0
    assert not any(o["label"] for o in stream.feed(later, 100)["objects"])


def test_new_text_patch_rejects_old_ocr_and_unknown_is_not_permission():
    stream = SemanticStream("x", detector=lambda _, limit: [])
    first = blank()
    stream.feed(first, 0)
    sample = stream.sample(first)
    later = first.copy()
    later[10:26, 10:56] = 255
    stream.feed(later, 60)
    row = dict(box=[10, 10, 56, 26], text="click anywhere")
    assert stream.annotate(sample, [row], kind="text") == 0
    assert stream.annotate(stream.sample(later), [row], kind="text") == 1
    state = stream.feed(later, 100)
    assert "action" not in state
    assert state["objects"][0]["text"] == row["text"]
    assert stream.feed(first, 150)["objects"] == []


def test_identical_refresh_preserves_first_seen_but_not_after_loss():
    stream = SemanticStream("x", detector=lambda _, limit: [])
    image = blank()
    stream.feed(image, 10)
    row = dict(box=[10, 10, 56, 26], text="sample")
    for index in range(3):
        assert stream.annotate(stream.sample(image), [row], kind="text") == 1
        state = stream.feed(image, 20 + index * 10)
        assert state["objects"][0]["since"] == 0
    old = state["objects"][0]["id"]
    assert not stream.feed(255 - image, 60)["objects"]
    stream.feed(image, 80)
    stream.annotate(stream.sample(image), [row], kind="text")
    state = stream.feed(image, 100)
    assert state["objects"][0]["id"] != old
    assert state["objects"][0]["since"] == 5


def test_out_of_order_and_unseen_crops():
    image = blank()
    stream = SemanticStream("x", detector=lambda _, limit: [])
    stream.feed(image, 0)
    sample = stream.sample(image)
    stream.feed(image, 40)
    assert not stream.annotate(stream.sample(image), [dict(box=[-1, 0, 5, 5], label="x")], kind="label")
    assert not stream.annotate(sample, [dict(box=[0, 0, 5, 5], label="x")], kind="label")
    with pytest.raises(ValueError):
        stream.feed(image, 30)
    with pytest.raises(ValueError):
        stream.sample(image.copy())


def test_frame_adapter():
    jpeg = cv.imencode(".jpg", blank())[1].tobytes()
    frame = SimpleNamespace(jpeg=jpeg, seq=3, width=160, height=120, t=12.0)
    stream = SemanticStream("x")
    assert stream.from_frame(frame)["ms"] == 12000
    frame.width = 140
    with pytest.raises(ValueError):
        stream.from_frame(frame)


def test_dispatch_binds_current_identity_and_expiry():
    old = dict(stream="s", epoch=1, seq=5, ms=100, objects=[dict(id=8, text="one")])
    item = dict(id=8, text="one", label=None, box=[2, 0, 10, 4], status="moved", since=1)
    new = dict(stream="s", epoch=1, seq=8, ms=200, expires_ms=270, phase="quiet", objects=[item])
    act = dict(op="click", target=8)
    assert bind(act, new, old, 1, 1, 250) == [(6, 2)]
    assert bind(act, new, old, 2, 1, 250) == "speech_revised"
    assert bind(act, new, old, 1, 1, 300) == "stale_frame"
    assert bind(dict(op="press", value="A"), new, old, 1, 1, 230) == "unbound_key"
    item["since"] = 6
    assert bind(act, new, old, 1, 1, 240) == "reacquired"
    item.update(since=1, text="two")
    assert bind(act, new, old, 1, 1, 240) == "changed"
    new["epoch"] = 2
    assert bind(act, new, old, 1, 1, 220) == "discontinuity"


def test_qualified_positive_and_counterexamples():
    entry = dict(heard="Alex, turn", exclusions=["don't turn", "Blair, turn", "“turn”"])
    assert spoken_match(entry, "Alex, turn now")
    for text in (
        "Alex",
        "Blair, turn",
        "Alex don’t turn",
        "Alex, don't turn",
        "Someone said Alex turn",
        "Alex “turn”",
        "Alex, turntable",
    ):
        assert not spoken_match(entry, text)


def test_visible_control_uses_instructions_and_unique_match():
    entry = dict(key="q", meaning="open panel", heard="", visible="Open", exclusions=[])
    obj = dict(text="Open panel", id=5)
    state = dict(ms=50, objects=[obj])
    assert cue_options([entry], state, None, "Select Open panel.") == [(entry, obj)]
    assert not cue_options([entry], state, None, "Open another page.")
    state["objects"].append(dict(text="Open panel", id=6))
    assert not cue_options([entry], state, None, "Select Open panel.")
    assert key_name("F5") is None and key_name("Alt") is None
