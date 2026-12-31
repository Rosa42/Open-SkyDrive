from io import BytesIO
import json

import pytest
from PIL import Image, ImageDraw
from test_visual_delta import canvas, line

from visible_policy import Visible, LocalModels
from owl_policy import LITE_KEYS


def frame(pic):
    buf = BytesIO()
    page = Image.new("RGB", (1920, 1080), "white")
    page.paste(pic)
    page.save(buf, format="PNG")
    return buf.getvalue()


START = frame(canvas(highlight=False))
FOCUSED = frame(canvas(True))
GOAL = "Find a record in Athens"
CLICK = dict(action="click", target="t1", expect="Find")
KEY = dict(action="key", key="ctrl+f", expect="Find")
TYPE = dict(action="type", field="City", text="Athens", expect="Athens")
STOP = dict(action="done", expect="")
POINT = dict(action="locate", control="magnifying glass", expect="Find")
LINE = line("City")


def trial(rows, proposals, locate=None, **options):
    seen = []
    steps = iter(rows)
    choices = iter(proposals)

    def plan(request):
        seen.append(request)
        return json.dumps(next(choices))

    def ground(image, control):
        assert control == "magnifying glass"
        return locate

    return Visible(lambda img: next(steps), plan, ground, **options), seen


def test_prior_expectation_checked_before_next_plan_no_stale_ids():
    page = canvas()
    ImageDraw.Draw(page).rectangle((46, 108, 94, 124), fill="black")
    new = [LINE, line("Find", y=105)]
    p, seen = trial([[LINE], new, new], [KEY, CLICK, STOP])
    moves = []
    for image in (START, frame(page), frame(page)):
        moves.append(p(GOAL, image, moves.copy()))
    assert moves[0] == {"action": "key", "keys": ["ctrl", "f"]}
    assert moves[1]["action"] == "click" and moves[1]["coordinate"][1] > 95
    assert seen[1].context["previous_check"] == "appeared"
    assert seen[2].context["previous_check"] == "preexisting"
    assert seen[1].context["controls"][0]["label"] == "Find"
    assert seen[2].context["controls"][0]["label"] == "City"
    assert seen[1].context["available_keys"] == list(LITE_KEYS)
    assert [r["readback"] for r in p.trace.events] == ["unspecified", "appeared", "preexisting"]
    assert not any(x in json.dumps(p.trace.events) for x in ("Athens", "City", "Find", "ctrl", "coordinate"))


def test_focus_necessary_for_typing_and_repetition_blocked():
    p, seen = trial([[LINE]] * 4, [KEY, TYPE, KEY, TYPE])
    moves = []
    for image in (START, FOCUSED, START, FOCUSED):
        moves.append(p(GOAL, image, moves.copy()))
    assert [m["action"] for m in moves] == ["key", "type", "key", "screenshot"]
    assert '"type"' not in json.dumps([v["properties"]["action"]["enum"][0] for v in seen[0].schema["oneOf"]])
    assert seen[1].context["focus_label"] == "City"
    assert p.trace.events[-1]["source"] == "held"
    assert "Athens" not in json.dumps(p.trace.events)


@pytest.mark.parametrize(
    "request_",
    [
        dict(KEY, key="ctrl+alt+t"),
        dict(KEY, script="x"),
        dict(KEY, expect="x\n"),
        dict(CLICK, target="t20"),
        dict(CLICK, coordinate=[50, 50]),
        dict(POINT, control=""),
        dict(STOP, expect="a" * 65),
        dict(POINT, action="command"),
    ],
)
def test_no_invalid_requests_or_retries(request_):
    p, seen = trial([[LINE]], [request_])
    with pytest.raises(ValueError):
        p(GOAL, START, [])
    with pytest.raises(ValueError):
        p(GOAL, START, [])
    assert len(seen) == 1 and p.trace.events == []


@pytest.mark.parametrize("reply", [TYPE, dict(TYPE, field="Country"), dict(TYPE, text="different")])
def test_unconfirmed_text_never_sent(reply):
    p, seen = trial([[LINE], [LINE]], [KEY, reply])
    first = p(GOAL, START, [])
    second = p(GOAL, START if reply == TYPE else FOCUSED, [first])
    assert second == {"action": "screenshot"} and p.trace.events[-1]["source"] == "held"


@pytest.mark.parametrize("xy", [None, [94, 103]])
def test_visual_fallback_uses_current_frame_or_waits(xy):
    p, seen = trial([[]], [POINT], locate=xy)
    result = p(GOAL, START, [])
    assert result == ({"action": "click", "coordinate": xy} if xy else {"action": "screenshot"})
    assert p.trace.events[-1]["route"] == "locate"


def test_wrong_receipt_and_budget_exhaustion():
    p, seen = trial([[LINE]], [KEY])
    first = p(GOAL, START, [])
    first["keys"][0] = "alt"
    with pytest.raises(ValueError):
        p(GOAL, START, [first])
    assert len(seen) == 1
    p, seen = trial([[]] * 8, [dict(action="wait", expect="")] * 8)
    hist = []
    for _ in range(8):
        hist.append(p(GOAL, START, hist.copy()))
    with pytest.raises(ValueError):
        p(GOAL, START, hist)
    assert len(seen) == 8


def test_stale_model_answer_discarded():
    now = [10]
    p, seen = trial([[LINE]], [KEY], clock=lambda: now[0])

    def slow(request):
        now[0] += 105
        return json.dumps(KEY)

    p.plan = slow
    with pytest.raises(TimeoutError):
        p(GOAL, START, [])
    assert not p.trace.events


def test_alternating_actions_cannot_reopen_same_loop():
    p, seen = trial([[LINE]] * 4, [CLICK] * 4)
    h = []
    for image in [START, frame(Image.new("RGB", (500, 500), "black"))] * 2:
        h.append(p(GOAL, image, h.copy()))
    assert h[-1]["action"] == "screenshot"
    assert p.trace.events[-1]["source"] == "held"


def test_identical_titles_are_not_concrete_targets_and_old_labels_are_remembered():
    p, seen = trial([[LINE, line("File"), line("File", y=60)], []], [CLICK, STOP])
    first = p(GOAL, START, [])
    p(GOAL, START, [first])
    assert [r["label"] for r in seen[0].context["controls"]] == ["City"]
    assert seen[1].context["previous_actions"] == [dict(action="click", label="City")]


def test_no_focus_claim_for_newly_opened_field_or_still_frame():
    p, seen = trial([[], [LINE], [LINE]], [KEY, TYPE, TYPE])
    first = p(GOAL, START, [])
    second = p(GOAL, FOCUSED, [first])
    last = p(GOAL, FOCUSED, [first, second])
    assert second == last == {"action": "screenshot"}
    assert all(e.context["focus_label"] is None for e in seen)


def test_isolated_sequential_models_always_close_before_switch():
    from contextlib import contextmanager

    events = []

    @contextmanager
    def start(kind):
        events.append("start_" + kind)
        try:
            yield kind
        finally:
            events.append("stop_" + kind)

    with LocalModels(start) as models:
        assert models.get("planner") == "planner"
        assert models.get("planner") == "planner"
        assert models.get("vision") == "vision"
        assert models.get("planner") == "planner"
    assert events == ["start_planner", "stop_planner", "start_vision", "stop_vision", "start_planner", "stop_planner"]
