"""Synthetic instructions, mocked local clause extraction and measured frame boxes."""

from copy import deepcopy
import json
from types import SimpleNamespace
from unittest.mock import Mock, patch

import pytest

if __package__:
    from . import edit_steps, placement
else:
    import edit_steps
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


def panel_case():
    clause = "Drag the emblem or the badge"
    plan = dict(objects=[dict(name=n, style="graphic", clause=clause) for n in ("emblem", "badge")])
    area = snapshot()
    area["source"] = dict(stream="sample", epoch=1, seq=10, ms=1800, expires_ms=2000)
    area["elements"][1]["id"] = 7
    objects = [dict(id=7, box=area["elements"][1]["box"], status="tracked", since=5)]
    layout = dict(controls=[], paragraphs=[])
    for i, (text, box) in enumerate(
        [
            ("Emblem diameter", [580, 80, 700, 100]),
            ("2/8", [710, 80, 740, 100]),
            ("−", [580, 115, 650, 170]),
            ("+", [665, 115, 735, 170]),
        ],
        10,
    ):
        objects.append(dict(id=i, text=text, box=box, status="observed", evidence=dict(text=dict(seq=8, ms=1560))))
        if i >= 12:
            layout["controls"].append(dict(id=i, text=text, text_ids=[i], box=box, group=0, score=0.95))
    return dict(
        plan=plan,
        request="Move the emblem left",
        area=area,
        layout=layout,
        state=dict(**area["source"], objects=objects, phase="quiet"),
    )


def test_only_small_padding_overlap_in_a_same_sample_property_row():
    case = panel_case()
    title, meter = case["state"]["objects"][1:3]
    meter["box"][0] = title["box"][2] - 6
    assert placement.place(**case)
    meter["evidence"]["text"]["seq"] -= 1
    assert not placement.place(**case)
    meter["evidence"]["text"]["seq"] += 1
    meter["box"][0] = title["box"][2] - 14
    assert not placement.place(**case)


def test_only_a_current_property_reading_can_disambiguate_an_anonymous_graphic():
    case = panel_case()
    original = deepcopy(case)
    result = placement.place(**case)
    assert case == original
    assert not result["satisfied"] and result["points"][0] == [383, 245]
    assert "2/8" in result["reason"]
    assert placement.place(**dict(case, request="Move the badge left")) is None
    assert placement.place(**dict(case, request="Move the anchor left")) is None
    assert placement.place(**dict(case, request="Do not move the emblem left")) is None
    a, b = result["points"]
    rect = case["area"]["elements"][1]["box"]
    rect[:] = [v + b[i % 2] - a[i % 2] for i, v in enumerate(rect)]
    assert placement.place(**case)["satisfied"]
    case["state"]["objects"][1]["text"] = "Badge diameter"
    assert placement.place(**case) is None


def test_merged_reading_and_opposite_captions_in_a_reflected_layout():
    case = panel_case()
    objects = case["state"]["objects"]
    title = objects[1]
    title.update(text="Emblem opacity 2 / 8", box=[580, 187, 740, 208])
    objects.pop(2)
    for control, word in zip(case["layout"]["controls"], ("Less", "More")):
        control["text"] = next(o for o in objects if o["id"] == control["id"])["text"] = word
    assert placement.place(**case)["points"][0] == [383, 245]


def test_the_sign_and_external_caption_must_agree():
    case = panel_case()
    objects = case["state"]["objects"]
    extra = dict(objects[-1], id=89, text="Increase", box=[670, 175, 730, 190])
    objects.append(extra)
    assert placement.place(**case)
    extra["text"] = "Decrease"
    assert not placement.place(**case)


def test_offered_for_review_and_read_back_only_after_a_stable_same_track_measurement():
    case = panel_case()
    area, layout, state = case["area"], case["layout"], case["state"]
    layout["paragraphs"] = [dict(text=case["request"])]
    layout["controls"].append(dict(id=99, box=[15, 55, 63, 95], text="Accept", score=0.9, group=None))
    for control in layout["controls"]:
        control["selected"] = None
    speech = SimpleNamespace(
        ready=True, sentences=[SimpleNamespace(id=23, text=case["request"], final=True, end_ms=1400)]
    )
    edits = edit_steps.Edits(dict(confirm="Accept", placement=case["plan"]), lambda **kwargs: None)

    def observe(seq):
        state.update(seq=seq, ms=1800 + (seq - 10) * 40, expires_ms=1950 + (seq - 10) * 40)
        area["source"].update({k: state[k] for k in area["source"]})
        with (
            patch.object(edit_steps, "analyze_controls", return_value=layout),
            patch.object(edit_steps, "analyze_workarea", return_value=area),
        ):
            return edits.observe(None, state, speech)

    assert not observe(10)
    offered = observe(11)
    assert offered["action"] == "place" and offered["target"] == 7
    decider = Mock()
    decider.choose.return_value = SimpleNamespace(
        choice="wait", needs_review=True, confidence=0.5, route="mock", latency_ms=1
    )
    assert edit_steps.decide(decider, offered)["selection"] == "wait" and not edits.pending
    decider.choose.return_value.choice = "drag"
    assert edit_steps.decide(decider, offered)["selection"] == "drag"
    edits.receipt(offered)
    assert not observe(12) and not observe(13)
    a, b = offered["points"]
    shape = area["elements"][1]
    shape["box"][:] = [v + b[i % 2] - a[i % 2] for i, v in enumerate(shape["box"])]
    shape["id"] = state["objects"][0]["id"] = 53
    assert not observe(14) and not observe(15)
    shape["id"] = state["objects"][0]["id"] = 7
    state["objects"][1]["text"] = "Badge diameter"
    assert not observe(16) and not observe(17)
    state["objects"][1]["text"] = "Emblem diameter"
    assert not observe(18)
    assert observe(19)["action"] == "confirm"


@pytest.mark.parametrize(
    "fault",
    [
        "other_graphic",
        "name_conflict",
        "ambiguous_track",
        "newer_track",
        "no_id",
        "detached_readout",
        "mixed_samples",
        "stale",
        "future",
        "reset",
        "wrong_epoch",
        "wrong_frame",
        "expired",
        "visual",
        "missing_evidence",
        "extra_readout",
        "wrong_owner",
        "negation",
        "no_property",
        "impossible",
        "zero_max",
        "bad_ratio",
        "rival_header",
        "ungrouped",
        "same_polarity",
        "unbound",
        "low_score",
        "separate_group",
        "caption_conflict",
        "orphan",
        "other_group_nearby",
        "extra_sibling",
        "inside_canvas",
    ],
)
def test_unverified_property_never_identifies_a_graphic(fault):
    case = panel_case()
    area, state, layout = case["area"], case["state"], case["layout"]
    objects = state["objects"]
    shape, title, reading, minus, plus = objects
    first, second = layout["controls"]
    if fault == "other_graphic":
        area["elements"].append(dict(area["elements"][1], id=16, box=[100, 215, 160, 290]))
    elif fault == "name_conflict":
        area["elements"][1]["text"] = "badge"
    elif fault == "ambiguous_track":
        shape["status"] = "ambiguous"
    elif fault == "newer_track":
        shape["since"] = 9
    elif fault == "no_id":
        area["elements"][1].pop("id")
    elif fault == "detached_readout":
        reading["box"] = [710, 340, 740, 360]
    elif fault == "mixed_samples":
        title["evidence"]["text"]["seq"] -= 1
    elif fault in ("stale", "future"):
        for o in objects[1:]:
            o["evidence"]["text"]["ms"] = 10 if fault == "stale" else 1820
    elif fault == "reset":
        state["reset"] = "stream"
    elif fault == "wrong_epoch":
        area["source"]["epoch"] += 1
    elif fault == "wrong_frame":
        state["seq"] += 1
    elif fault == "expired":
        state["expires_ms"] = area["source"]["expires_ms"] = 1700
    elif fault == "visual":
        minus["evidence"]["visual"] = {}
    elif fault == "missing_evidence":
        reading.pop("evidence")
    elif fault == "extra_readout":
        objects.append(dict(reading, id=999, text="4/8"))
    elif fault in ("wrong_owner", "negation", "no_property"):
        title["text"] = dict(wrong_owner="Badges diameter", negation="Emblem not", no_property="Emblem")[fault]
    elif fault in ("impossible", "zero_max", "bad_ratio"):
        reading["text"] = dict(impossible="9/8", zero_max="0/0", bad_ratio="2 of ?")[fault]
    elif fault == "rival_header":
        objects.append(dict(title, id=999, text="Badge diameter"))
    elif fault == "ungrouped":
        first["group"] = second["group"] = None
    elif fault == "same_polarity":
        first["text"] = minus["text"] = "+"
    elif fault == "unbound":
        second["id"] = None
    elif fault == "low_score":
        first["score"] = 0.2
    elif fault == "separate_group":
        first["group"] = 1
    elif fault == "caption_conflict":
        objects.append(dict(plus, id=999, text="Decrease"))
    elif fault == "orphan":
        second["text_ids"] = [990]
    elif fault == "other_group_nearby":
        layout["controls"] += [dict(c, group=2) for c in layout["controls"]]
    elif fault == "extra_sibling":
        layout["controls"].append(dict(first, id=66))
    elif fault == "inside_canvas":
        area["box"][2] = 800
    assert placement.place(**case) is None


@pytest.mark.parametrize(
    "text",
    ["Only the emblem: move it to the lower right", "Just the emblem, drag it to the bottom right", "Only emblem put it on the lower right"],
)
def test_focused_pronoun_must_refer_to_the_only_explicit_object(text):
    expected = placement.place(PLAN, "Move the emblem to the lower right", snapshot())
    assert expected and placement.place(PLAN, text, snapshot()) == expected


@pytest.mark.parametrize(
    "text",
    [
        "Only if the emblem: move it right",
        "Only the emblem, do not move it right",
        "Only the emblem: drag them right",
        "Only the emblem: move it below the caption",
        "Only the emblem: move it to the right if visible",
        "Just the emblem. Now drag it down",
        "The emblem or caption: move it up",
        "Only the emblem: move it to the left and right",
    ],
)
def test_a_focus_marker_does_not_authorize_an_unresolved_pronoun(text):
    assert placement.place(PLAN, text, snapshot()) is None


def test_request_panel_must_never_supply_the_draggable_element():
    data = snapshot()
    request = "Place the emblem at the top"
    panel = dict(text=request, box=[92, 58, 267, 96], region=0)
    layout = dict(paragraphs=[panel], controls=[], regions=[list(data["box"])])
    assert placement.place(PLAN, request, data, layout=layout) is None
