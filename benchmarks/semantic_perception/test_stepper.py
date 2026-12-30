"""Synthetic panel observations. No OCR engine or external state required."""

from copy import deepcopy
import json

import pytest

if __package__:
    from . import stepper
else:
    import stepper


SCOPE = "Press the plus and minus buttons to resize the badge or the heading."


def panel(value=2, maximum=6, *, request="Make the badge larger.", seq=8):
    stamp = dict(seq=seq - 1, ms=100 * (seq - 1))
    state = dict(
        stream="example",
        epoch=2,
        seq=seq,
        ms=100 * seq,
        expires_ms=100 * seq + 250,
        phase="quiet",
        objects=[],
    )
    layout = dict(controls=[], paragraphs=[])
    for i, (text, rect) in enumerate(
        [
            ("Badge size", [100, 100, 183, 120]),
            (f"{value} / {maximum}", [197, 100, 240, 120]),
            ("−", [100, 134, 163, 194]),
            ("+", [177, 134, 240, 194]),
        ],
        1,
    ):
        state["objects"].append(
            dict(id=i, status="observed", box=rect.copy(), text=text, evidence=dict(text=stamp.copy()))
        )
        if i >= 3:
            layout["controls"].append(dict(id=i, group=1, text_ids=[i], score=0.9, text=text, box=rect))
    return dict(plan=stepper.extract(SCOPE), request=request, state=state, layout=layout)


def advance(old, case):
    return stepper.readback(old, case["state"], case["layout"])


def test_one_relative_step_survives_reversal_and_does_not_retrigger():
    case = panel()
    before = deepcopy(case)
    action = stepper.propose(**case)
    assert case == before
    assert action["current"] == action["value"] == 2
    assert action["goal"] == action["next_value"] == 3 and action["maximum"] == 6
    assert action["owner"] == "badge" and action["id"] == action["target"] == 4
    assert action["button"] == action["box"] == case["layout"]["controls"][1]["box"]
    assert not action["satisfied"]
    assert not advance(action, panel(2, seq=10))
    read = advance(action, panel(3, seq=10))
    assert read["satisfied"] and read["current"] == read["goal"] == 3
    assert read["target"] is None and read["button"] is None and not advance(read, panel(4, seq=12))
    case["request"] = "Please make the badge smaller!"
    for c, o in zip(case["layout"]["controls"], case["state"]["objects"][2:]):
        o["text"] = c["text"] = "+" if o["id"] == 3 else "-"
    reverse = stepper.propose(**case)
    assert reverse["id"] == 4 and reverse["goal"] == 1


def test_absolute_changes_one_at_a_time_then_stops():
    request = "Set the badge size to 1."
    previous = stepper.propose(**panel(4, request=request))
    for i, value in enumerate((3, 2, 1), 1):
        assert previous["target"] == 3 and previous["goal"] == 1 and previous["next_value"] == value
        previous = advance(previous, panel(value, request=request, seq=8 + i * 2))
    assert previous["satisfied"] and previous["target"] is None
    assert stepper.propose(**panel(1, request=request))["satisfied"]


def test_unquantified_size_comparison_binds_one_step_to_the_initial_reading():
    request = "Would you please make the badge bigger?"
    # A question mark remains outside the existing imperative grammar.
    assert not stepper.propose(**panel(request=request))
    action = stepper.propose(**panel(5, 9, request="Make the badge bigger."))
    assert action and action["current"] == 5 and action["target"] == 4
    assert action["initial"] == 5 and action["goal"] == action["next_value"] == 6
    assert not advance(action, panel(6, 9, seq=9))  # Sampled before delivery.
    assert not advance(action, panel(5, 9, seq=12))
    assert not advance(action, panel(7, 9, seq=12))
    result = advance(action, panel(6, 9, seq=12))
    assert result and result["satisfied"] and result["target"] is None
    assert not advance(result, panel(7, 9, seq=15))
    assert not stepper.propose(**panel(9, 9, request="Make the badge bigger"))


def test_relative_inference_cannot_be_presented_or_read_back_as_an_explicit_value():
    relative = stepper.propose(**panel(request="Make the badge larger."))
    explicit = stepper.propose(**panel(request="Set the badge size to 3."))
    assert relative["relative"] and "one step" in relative["reason"].casefold()
    assert "requested level" not in relative["reason"]
    assert not explicit["relative"]
    assert explicit["reason"] == "badge size reads 2/6. The requested level is 3."
    assert not advance(dict(relative, request=explicit["request"]), panel(3, seq=12))
    assert not advance(dict(explicit, request=relative["request"]), panel(3, seq=12))
    confirmed = advance(relative, panel(3, seq=12))
    assert confirmed["relative"] and confirmed["goal"] == 3 and confirmed["initial"] == 2
    assert "one step" in confirmed["reason"].casefold()


def test_size_comparison_needs_a_permitted_direction_and_matching_property():
    case = panel(request="Make the badge bigger")
    case["plan"] = stepper.extract("Press minus to decrease the badge size.")
    assert not stepper.propose(**case)
    case["plan"] = stepper.extract("Use + and - to adjust the badge opacity.")
    case["state"]["objects"][0]["text"] = "Badge opacity"
    assert not stepper.propose(**case)
    case["request"] = "Make the badge opacity bigger"
    assert not stepper.propose(**case)


def test_separate_authorizations_and_json_round_trip():
    case = panel()
    case["plan"] = stepper.extract("Click + to increase the badge size. Click - to decrease the badge size.")
    first = json.loads(json.dumps(stepper.propose(**case), allow_nan=False))
    assert first["target"] == 4
    assert advance(first, panel(3, seq=12))["satisfied"]
    case["request"] = "Make the badge smaller"
    assert stepper.propose(**case)["target"] == 3
    assert not stepper.propose(**panel(1, request="Make the badge smaller"))


def test_padding_in_the_reading_but_not_overprinted_values():
    case = panel()
    title, meter = case["state"]["objects"][:2]
    meter["box"][0] = title["box"][2] - 7
    assert stepper.propose(**case)["next_value"] == 3
    meter["box"][0] -= 8
    assert not stepper.propose(**case)


def test_changed_header_set_and_cross_source_evidence_cannot_advance():
    case = panel(3, seq=12)
    first = stepper.propose(**panel())
    objects = case["state"]["objects"]
    objects.append(dict(objects[0], id=18, box=[30, 30, 100, 55], text="Heading size"))
    assert not advance(first, case)
    objects.pop()
    for obj in objects:
        obj["evidence"]["text"]["epoch"] = 20
    assert not advance(first, case)


def test_adjacent_legends_require_a_separate_grounded_surface():
    case = panel(request="Set the output gain to 6.")
    case["plan"] = stepper.extract("Adjust the gain of the output with − or +.")
    objects = case["state"]["objects"]
    objects[0].update(text="Output gain 2 / 6", box=[100, 100, 240, 120])
    objects.pop(1)
    for control, word in zip(case["layout"]["controls"], ("Less", "More")):
        x, _, r, b = control["box"]
        control.update(text=word)
        label = objects[control["id"] - 2]
        label.update(text=word, box=[x + 6, b + 4, r - 6, b + 20])
    assert not stepper.propose(**case)
    for c in case["layout"]["controls"]:
        c["id"] += 10
        objects.append(dict(id=c["id"], status="tracked", box=c["box"], since=2))
    result = stepper.propose(**case)
    assert result["target"] == 14 and result["next_value"] == 3 and result["goal"] == 6
    assert result["button"] != objects[2]["box"]


@pytest.mark.parametrize(
    "instructions",
    [
        "Do not use + or - to resize the badge.",
        "Use + or - to resize the badge if asked to.",
        "Press + or − to resize the badge. Never resize the badge.",
        "Press + or − to resize the badge. Do not change the badge.",
        "Press + or - to resize the heading.",
        "Use − to resize the badge.",
        "Use the buttons to resize the badge.",
        "Use +/- to resize the badge and then save.",
        "Use + or - to adjust the badge opacity.",
        "Click +. Drag a badge.",
    ],
)
def test_permission_must_name_this_owner_property_and_direction(instructions):
    case = panel()
    case["plan"] = stepper.extract(instructions)
    assert not stepper.propose(**case)


@pytest.mark.parametrize(
    "text",
    [
        "Do not make the badge larger",
        "Make it smaller",
        "Make the heading smaller",
        "Make the badger larger",
        "Make the badge larger than the heading",
        "Make the badge smaller twice",
        "Make the badge 2 steps larger",
        "Make the badge larger if needed",
        "Make the badge larger and the heading smaller",
        "Make the badge bigger twice",
        "Make the badge much bigger",
        "Make the badge bigger than the heading",
        "Do not make the badge bigger",
        "Make the badge bigger, actually smaller",
        "Make the heading and the badge bigger",
        "Set the badge to 7",
        "Set the badge to -1",
        "Set the badge to 2.5",
        "Set the badge to 3/6",
        "Set the badge gain to 4",
        "Set the badge to 0",
        "Set the badge to at least 3",
        "Set the badge to 5?",
    ],
)
def test_ambiguous_negative_and_unbounded_requests_abstain(text):
    assert not stepper.propose(**panel(request=text))


@pytest.mark.parametrize(
    "fault",
    [
        "owner",
        "title",
        "fraction",
        "maximum",
        "bound",
        "same",
        "extra",
        "conflict",
        "score",
        "distance",
        "group",
        "overlap",
        "time",
        "future",
        "mixed",
        "missing",
        "visual",
        "ambiguous",
        "inactive",
        "expired",
        "duplicate",
        "reset",
        "missing_id",
        "caption_mismatch",
        "two_pairs",
        "new_surface",
    ],
)
def test_unverified_panel_abstains(fault):
    case = panel()
    state = case["state"]
    rows = state["objects"]
    controls = case["layout"]["controls"]
    title, meter, minus, plus = rows
    a, b = controls
    if fault == "owner":
        title["text"] = "Heading size"
    elif fault == "title":
        title["text"] = "Badge"
    elif fault == "fraction":
        meter["text"] = "n / 3"
    elif fault == "maximum":
        meter["text"] = "7 / 6"
    elif fault == "bound":
        meter["text"] = "6 / 6"
    elif fault == "same":
        a["text"] = minus["text"] = "+"
    elif fault == "extra":
        rows.append(dict(meter, id=81, box=[280, 100, 330, 125]))
    elif fault == "conflict":
        rows.append(dict(plus, id=51, box=[180, 198, 230, 211], text="Decrease"))
    elif fault == "score":
        a["score"] = 0.1
    elif fault == "distance":
        meter["box"] = [340, 100, 405, 120]
    elif fault == "group":
        a["group"] = None
    elif fault == "overlap":
        a["box"] = b["box"]
    elif fault == "time":
        state.update(ms=3000, expires_ms=3100)
    elif fault == "future":
        meter["evidence"]["text"].update(seq=10)
    elif fault == "mixed":
        minus["evidence"]["text"]["seq"] -= 1
    elif fault == "missing":
        plus.pop("evidence")
    elif fault == "visual":
        meter["evidence"]["visual"] = {}
    elif fault == "ambiguous":
        minus["status"] = "ambiguous"
    elif fault == "inactive":
        b["disabled"] = True
    elif fault == "expired":
        state["expires_ms"] = state["ms"] - 1
    elif fault == "duplicate":
        rows.append(dict(plus))
    elif fault == "reset":
        state["reset"] = "epoch"
    elif fault == "missing_id":
        b["id"] = None
    elif fault == "caption_mismatch":
        b["text_ids"] = [1]
    elif fault == "two_pairs":
        controls.extend([dict(a, group=4), dict(b, group=4)])
    elif fault == "new_surface":
        plus["since"] = state["seq"]
    assert not stepper.propose(**case)


@pytest.mark.parametrize("fault", ["skip", "wrong_direction", "limit", "stale", "epoch", "stream", "site", "label"])
def test_readback_requires_an_observed_post_click_unit_change(fault):
    first = stepper.propose(**panel())
    after = panel(3, seq=12)
    state = after["state"]
    if fault == "skip":
        after = panel(4, seq=12)
    elif fault == "wrong_direction":
        after = panel(1, seq=12)
    elif fault == "limit":
        after = panel(3, 7, seq=12)
    elif fault == "stale":
        after = panel(3, seq=9)
    elif fault == "epoch":
        state["epoch"] += 1
    elif fault == "stream":
        state["stream"] += "b"
    elif fault == "site":
        for row in state["objects"] + after["layout"]["controls"]:
            row["box"] = [x + 140 for x in row["box"]]
    elif fault == "label":
        state["objects"][0]["text"] = "Badge height"
    assert not advance(first, after)
