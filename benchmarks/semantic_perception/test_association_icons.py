"""Generated record sets and option panels. No model or application input."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock

import cv2 as cv
import pytest

from freefall.perception.records import analyze_records
from freefall.perception.visual_records import field_icon, verify_icons

if __package__:
    from .association_actions import Associations, choose
    from .relation_memory import Memory
    from .test_records import caption, region, screen
else:
    from association_actions import Associations, choose
    from relation_memory import Memory
    from test_records import caption, region, screen


def mark(image, kind, x, y, scale):
    color = [(30, 202, 248), (234, 53, 50), (144, 178, 14)][kind]
    if kind == 0:
        cv.circle(image, (x, y), scale, color, -1)
    elif kind == 1:
        cv.rectangle(image, (x - scale, y - scale), (x + scale, y + scale), color, -1)
    else:
        cv.ellipse(image, (x, y), (scale, scale * 2 // 3), 0, 0, 360, color, -1)


def study(symbols=(0, 1, 2)):
    image, packet = screen()
    for i, (value, symbol) in enumerate(zip(("Folder", "Archive", "Calendar"), symbols)):
        x, y = 150, 60 + i * 108
        region(image, packet, i, x, y, 380, 84)
        caption(image, packet, "User" + str(i), x + 50, y + 42)
        mark(image, symbol, x + 199, y + 42, 16)
        caption(image, packet, value, x + 268, y + 42)
    return image, packet


def panel(symbols=(2, 0, 1), names=("Calendar", "Folde", "Archive")):
    image, packet = screen()
    caption(image, packet, "User0", 350, 140)
    for i, (value, symbol) in enumerate(zip(names, symbols)):
        x, y = 95 + i * 172, 183
        region(image, packet, i, x, y, 150, 117)
        image[y : y + 117, x : x + 150] = (50, 60, 83)
        if symbol is not None:
            mark(image, symbol, x + 75, y + 40, 21)
        caption(image, packet, value, x + 75, y + 88)
    return image, packet


def learned(symbols=(0, 1, 2)):
    image, packet = study(symbols)
    record = analyze_records(image, packet)
    assert record["complete"] and record["stable"]
    m = Memory()
    assert m.learn(record["records"], packet["ms"], image=image)
    assert len(m.icons) == len(symbols)
    return m


def query(m, *args, **kwargs):
    img, state = panel(*args, **kwargs)
    record = analyze_records(img, state)
    assert record["complete"] and record["stable"]
    return m.query(record, image=img, objects=state["objects"])


def test_visual_proof_is_bidirectional_and_survives_reordering_and_rescaling():
    m = learned()
    first = query(m)
    assert first["value"] == "folder" and first["observed_value"] == "folde"
    assert first["criterion"] == "visual_and_text"
    assert min(first["visual"].values()) > 0.1
    json.dumps(first, allow_nan=False)
    second = query(m, symbols=(0, 1, 2), names=("Filder", "Archive", "Calendar"))
    assert second["point"][0] < first["point"][0]
    model = Mock()
    model.choose.return_value = SimpleNamespace(
        choice="wait", needs_review=False, confidence=0.98, route="fake", latency_ms=0
    )
    assert choose(model, "Select the associated entry", dict(source="association", **first))["selection"] == "wait"
    context, options = model.choose.call_args.args
    assert "'folde'" in context and "folder" in context and "folde " in options["select"]


@pytest.mark.parametrize(
    "shown",
    [
        (2, 1, 0),  # Near spelling but wrong icon.
        (0, 0, 1),  # Duplicate at destination.
        (2, 0, None),  # Missing competitor.
    ],
)
def test_no_approximate_authority_from_spelling_alone(shown):
    assert not query(learned(), symbols=shown)


def test_spacing_alias_needs_the_same_independent_icon_evidence():
    m = learned()
    names = ("Calendar", "Fold er", "Archive")
    assert query(m, names=names)["observed_value"] == "fold er"
    assert not query(m, names=names, symbols=(2, 1, 0))
    assert not query(m, names=("Folder s", "Fold er", "Archive"), symbols=(2, 1, 0))
    assert not query(m, names=("Fol der", "Fold er", "Archive"))
    assert not query(m, names=("Calendar", "F old er", "Archive"))
    assert not query(m, names=("Calendar", "Folde r", "Archive"))


def test_duplicate_source_or_label_competition_refuses():
    assert not query(learned((0, 0, 2)))
    m = learned()
    assert not query(m, names=("FildER", "Folde", "Archive"))
    assert not query(m, names=("Calendar", "Field", "Archive"))
    assert not query(m, names=("Calendar", "Fold3r", "Archive"))
    m.clear()
    assert not m.icons and not query(m)


def test_no_transfer_to_unseen_values_or_unstable_options():
    m = learned()
    image, state = panel()
    original = analyze_records(image, state)
    options = {"image": image, "objects": state["objects"]}
    assert not m.query(original)
    assert not m.query(dict(original, complete=False), **options)
    changed = deepcopy(original)
    changed["options"][0]["stable"] = False
    assert not m.query(changed, **options)
    m.current["user0"] = "folio"
    assert not query(m, names=("Archive", "Foli", "Calendar"))
    assert query(m, names=("Archive", "Folio", "Calendar"))["value"] == "folio"


def test_one_ocr_publication_is_not_a_second_reading():
    events = []
    controller = Associations({"match": ""}, lambda **kw: events.append(kw))
    speech = SimpleNamespace(sentences=(), ready=True, revision=4)
    image, packet = study()
    assert controller.observe(image, packet, speech, None) is None
    packet.update(seq=9, ms=270)
    assert controller.observe(image, packet, speech, None) is None
    assert not controller.memory.original
    for obj in packet["objects"]:
        if obj.get("text"):
            obj["evidence"]["text"].update(seq=8, ms=240)
    packet.update(seq=10, ms=300)
    controller.observe(image, packet, speech, None)
    assert controller.memory.icons
    choices, state = panel()
    state.update(seq=16, ms=480)
    result = controller.observe(choices, state, speech, None)
    assert result["source"] == "association" and result["criterion"] == "visual_and_text"
    learned = next(e for e in events if e["event"] == "learn")
    assert all(result[k] == learned[k] for k in ("epoch", "version", "revision"))
    assert result["speech_revision"] == 4 and result["complete"] is True
    controller.receipt(result)
    assert not controller.observe(choices, state, speech, None)
    controller.observe(image, dict(packet, reset="resize"), speech, None)
    assert not controller.memory.icons and controller.last_observation is None


def test_uniform_marks_of_different_shapes_are_not_equivalent():
    img, packet = panel()
    data = analyze_records(img, packet)
    option = data["options"][1]
    bounds = [o["box"] for o in packet["objects"] if o["id"] in option["text_ids"]]
    circle = field_icon(img, option["box"], bounds, 0)
    x, y = 95 + 172 + 75, 183 + 40
    cv.rectangle(img, (x - 21, y - 21), (x + 21, y + 21), (30, 202, 248), -1)
    square = field_icon(img, option["box"], bounds, 0)
    other = learned().icons["archive"]
    assert circle and square
    assert not verify_icons([circle, other], [square, other], 0, 0)
