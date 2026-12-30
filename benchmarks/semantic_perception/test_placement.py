"""Synthetic instructions, mocked local clause extraction and measured frame boxes."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

if __package__:
    from . import placement
else:
    import placement


CLAUSE = "Drag the caption and the emblem"
INSTRUCTIONS = "Use the pointer. " + CLAUSE + " freely within the workspace."
PLAN = dict(
    objects=[dict(name="caption", style="text", clause=CLAUSE), dict(name="emblem", style="graphic", clause=CLAUSE)]
)


def mock_planner(reply=PLAN):
    return SimpleNamespace(_complete=Mock(return_value=json.dumps(reply)))


def snapshot():
    return dict(
        box=[70, 42, 537, 441],
        reason="observed",
        ambiguous=False,
        elements=[
            dict(box=[150, 152, 312, 190], text_like=True, text="R7", draggable=True),
            dict(box=[354, 211, 413, 280], text_like=False, text="", draggable=True),
        ],
    )


def test_only_static_instructions_are_given_to_local_extractor():
    planner = mock_planner()
    plan = placement.extract(planner, INSTRUCTIONS)
    assert plan == PLAN
    request, timeout = planner._complete.call_args.args
    clauses = ["Drag the caption and the emblem freely within the workspace"]
    assert request.role == "planner" and request.context == dict(authorized_clauses=clauses)
    assert request.schema["properties"]["objects"]["items"]["properties"]["clause"] == {"enum": clauses}
    assert timeout > 0
    assert placement.place(plan, "Shift the caption to the top", snapshot())
    assert placement.place(plan, "Place the emblem on the left", snapshot())
    planner._complete.assert_called_once()


def test_local_planner_instance_uses_existing_backend_only():
    with patch.object(placement.local_planner, "_complete", return_value=json.dumps(PLAN)) as backend:
        assert placement.extract(placement.local_planner.LocalPlanner(), INSTRUCTIONS) == PLAN
        backend.assert_called_once()


def test_independent_drag_verbs_in_a_single_source_sentence():
    source = "You may drag the caption and drag the emblem."
    records = deepcopy(PLAN)
    for row in records["objects"]:
        row["clause"] = "drag the " + row["name"]
    assert placement.extract(mock_planner(records), source) == records


@pytest.mark.parametrize(
    "text",
    [
        "Click the emblem.",
        "Do not drag the caption.",
        "Never drag the emblem.",
        "Don't drag the emblem.",
        "Avoid dragging the caption.",
        "Wait until you can drag the emblem.",
    ],
)
def test_no_affirmative_drag_skips_inference(text):
    planner = mock_planner()
    assert placement.extract(planner, text) is None
    planner._complete.assert_not_called()


@pytest.mark.parametrize(
    "name,style,clause",
    [
        ("caption", "text", "Drag the caption to any corner"),
        ("emblem", "text", "Click the emblem"),
        ("workspace", "graphic", CLAUSE + " freely within the workspace"),
        ("capt", "text", "Drag the capt"),
        ("emblem", "unknown", CLAUSE),
        ("another", "text", CLAUSE),
    ],
)
def test_untrusted_quotes_do_not_authorize_extra_objects(name, style, clause):
    p = mock_planner(dict(objects=[dict(name=name, style=style, clause=clause)]))
    assert placement.extract(p, INSTRUCTIONS) is None


def test_clipped_prohibitions_and_destinations_are_not_authorizations():
    one = dict(objects=[dict(name="frame", style="graphic", clause="Drag the frame")])
    for text in (
        "Never drag the frame. Drag the emblem.",
        "Drag the frame. Do not drag the frame.",
        "Drag the frame holder.",
        "Drag the emblem onto the frame.",
    ):
        assert placement.extract(mock_planner(one), text) is None
    one["objects"][0]["clause"] = "Drag the emblem onto the frame"
    assert placement.extract(mock_planner(one), "Drag the emblem onto the frame.") is None
    one["objects"][0]["clause"] = "The frame can be dragged"
    assert placement.extract(mock_planner(one), "The frame can be dragged.") == one


@pytest.mark.parametrize("raw", ["{}", '{"objects":[],"objects":[]}', "unparsed", None, '{"objects":[null]}'])
def test_malformed_model_result_is_ignored(raw):
    assert placement.extract(SimpleNamespace(_complete=lambda *_: raw), INSTRUCTIONS) is None


@pytest.mark.parametrize(
    "sentence,axis,sign",
    [
        ("Put the caption on the left", 0, -1),
        ("Move the caption to the right side", 0, 1),
        ("Please slide the caption down", 1, 1),
        ("Raise the caption", 1, -1),
        ("Caption at the top", 1, -1),
        ("The caption should be lower", 1, 1),
        ("Could you shift the caption upwards?", 1, -1),
    ],
)
def test_one_axis_keeps_the_other_and_uses_current_measurement(sentence, axis, sign):
    s = snapshot()
    before = deepcopy(s)
    r = placement.place(PLAN, sentence, s)
    assert s == before and not r["satisfied"]
    assert r["option"] and r["reason"] and set(r) == {"option", "reason", "satisfied", "points"}
    a, b = r["points"]
    assert a == [231, 171]
    assert b[1 - axis] == a[1 - axis] and (b[axis] - a[axis]) * sign > 0
    assert not placement.place(PLAN, sentence, s)["satisfied"]
    rect = s["elements"][0]["box"]
    s["elements"][0]["box"] = [p + b[i % 2] - a[i % 2] for i, p in enumerate(rect)]
    measured = placement.place(PLAN, sentence, s)
    assert measured["satisfied"] and measured["points"] == [b, b]


def test_corner_includes_entire_odd_size_footprint_and_translates():
    s = snapshot()
    a, b = placement.place(PLAN, "Position the emblem in the upper-right corner", s)["points"]
    assert a == [383, 245] and b[1] < a[1] and b[0] > a[0]
    rect = s["elements"][1]["box"]
    delta = [b[i] - a[i] for i in (0, 1)]
    for i in (0, 1):
        assert s["box"][i] <= rect[i] + delta[i] < rect[i + 2] + delta[i] <= s["box"][i + 2]
    for obj in [s, *s["elements"]]:
        obj["box"] = [p + [97, 53][i % 2] for i, p in enumerate(obj["box"])]
    moved = placement.place(PLAN, "Emblem top right", s)
    assert moved["points"] == [[x + 97, y + 53] for x, y in (a, b)]


def test_center_with_or_without_another_axis():
    s = snapshot()
    assert placement.place(PLAN, "Center the emblem", s)["points"][1] == [303, 241]
    x, y = placement.place(PLAN, "Place the emblem at the bottom center", s)["points"][1]
    assert x == 303 and y > 245


@pytest.mark.parametrize(
    "text",
    [
        "Never move the caption up",
        "Make the caption taller",
        "Move the emblem",
        "Caption top or right",
        "Place the caption to the left of the emblem",
        "Move the emblem right of another",
        "Move the caption right and left",
        "Move it up",
        "Please pause",
        "Shift both captions down",
        "Drag the emblem from bottom to top",
        "Does the caption belong on the right?",
    ],
)
def test_ambiguous_or_unrelated_request_never_returns_a_drag(text):
    assert placement.place(PLAN, text, snapshot()) is None


@pytest.mark.parametrize(
    "problem", ["same_style", "ambiguous", "missing", "control_like", "outside", "too_big", "blocked"]
)
def test_ambiguous_or_unusable_geometry(problem):
    s = snapshot()
    obj = s["elements"][1]
    if problem == "same_style":
        s["elements"].append(dict(obj, box=[140, 224, 218, 290]))
    elif problem == "ambiguous":
        s["ambiguous"] = True
    elif problem == "missing":
        s["elements"].pop()
    elif problem == "control_like":
        obj["control_like"] = True
    elif problem == "outside":
        obj["box"][0] = -19
    elif problem == "too_big":
        obj["box"] = [72, 211, 536, 280]
    else:
        obj["draggable"] = False
    assert placement.place(PLAN, "Move the emblem left", s) is None


def test_matching_style_is_insufficient_if_several_names_have_it():
    s = snapshot()
    plan = deepcopy(PLAN)
    plan["objects"].append(dict(name="note", style="text", clause="Drag the note"))
    assert placement.place(plan, "Caption top", s) is None
    s["elements"][0]["text"] = "Caption"
    assert placement.place(plan, "Caption top", s)["points"][0] == [231, 171]


def test_only_graphics_own_exact_label_can_disambiguate():
    s = snapshot()
    plan = deepcopy(PLAN)
    plan["objects"].append(dict(name="symbol", style="graphic"))
    graphic = s["elements"][1]
    s["elements"][0]["text"] = "Emblem"
    assert placement.place(plan, "Move the emblem left", s) is None
    graphic["text"] = "Symbol"
    assert placement.place(PLAN, "Move the emblem left", s) is None
    graphic["text"] = "Emblem"
    assert placement.place(plan, "Move the emblem left", s)["points"][0] == [383, 245]
    s["elements"].append(dict(graphic, box=[130, 230, 190, 300]))
    assert placement.place(plan, "Move the emblem left", s) is None
