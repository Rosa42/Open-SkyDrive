from io import BytesIO
import json

import pytest
from PIL import Image

from route_hint import Route, parse, advise
from owl_policy import LITE_KEYS

HINT = {"milestones": ["Open settings", "Paper size visible"], "shortcut": "ctrl+p", "success": "Size reads A3"}
PNG = BytesIO()
Image.new("RGB", (1920, 1080), "gray").save(PNG, format="PNG")


@pytest.mark.parametrize("bad", [
    None, {}, [], dict(HINT, action="click"), dict(HINT, success=""), dict(HINT, success="x"*129),
    dict(HINT, milestones=[""]), dict(HINT, milestones="button"), dict(HINT, milestones=[]),
    dict(HINT, milestones=["a","b","c","d"]), dict(HINT, milestones=["a\ntext"]),
    dict(HINT, shortcut="ctrl+alt+t"), dict(HINT, shortcut=None), dict(HINT, coordinate=[500,500]),
])
def test_strict_hint(bad):
    with pytest.raises(ValueError):
        parse(json.dumps(bad), LITE_KEYS)


def test_raw_request_has_no_ambient_context():
    requests = []

    def complete(req, timeout):
        requests.append(req)
        return json.dumps(HINT)

    assert advise("Set paper size", LITE_KEYS, complete) == HINT
    assert requests[0].context == {"goal": "Set paper size", "available_shortcuts": list(LITE_KEYS)}
    assert requests[0].role == "planner"
    with pytest.raises(ValueError):
        parse('{"shortcut":"none",'+json.dumps(HINT)[1:], LITE_KEYS)


def test_one_hint_and_one_server_after_validation_reused_only_for_current_task():
    calls = []
    requests = []

    def plan(goal, keys):
        calls.append("plan")
        assert goal == "paper size" and keys == LITE_KEYS
        return HINT

    def ask(body):
        requests.append(body)
        calls.append("vision")
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"wait"}'}}]}

    policy = Route(plan, lambda: calls.append("load") or ask, lite=True)
    first = policy("paper size", PNG.getvalue(), [])
    assert first == {"action": "screenshot"}
    assert policy("paper size", PNG.getvalue(), [first]) == first
    assert calls == ["plan","load","vision","vision"]
    for item in requests:
        data = json.loads(item["messages"][-1]["content"][-1]["text"])
        assert data["route_hint"] == HINT and data["goal"] == "paper size" and "progress" not in data
        assert "A3" not in item["messages"][0]["content"]
    assert policy.summary["milestones"] == 2 and "paper" not in json.dumps(policy.summary).lower()
    with pytest.raises(ValueError):
        policy("other task", PNG.getvalue(), [first])
    with pytest.raises(ValueError):
        policy("paper size", PNG.getvalue(), [])
    assert len(calls) == 4


def test_invalid_input_and_failed_plan_do_not_load_vision_or_retry():
    calls = []

    def fail(*args):
        calls.append("error")
        raise TimeoutError

    policy = Route(fail, lambda: pytest.fail(), lite=True)
    with pytest.raises(ValueError):
        policy("  ", PNG.getvalue(), [])
    with pytest.raises(TimeoutError):
        policy("task", PNG.getvalue(), [])
    with pytest.raises(ValueError):
        policy("task", PNG.getvalue(), [])
    assert calls == ["error"]


def test_planner_reports_only_counts_and_timings():
    from types import SimpleNamespace
    from lite_smoke import run_plan

    class Guest:
        @staticmethod
        def evaluate(task, oracle, steps, decide):
            decide("private goal", PNG.getvalue(), [])
            return dict(id=task, reward=0, status="scored", episodes=[])

        @staticmethod
        def aggregate(rows):
            return len(rows)

    def ask(payload):
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"done"}'}}]}

    out = []
    run_plan(Guest(), ["t"], 8, lambda: Route(lambda *_: HINT, lambda: ask, lite=True),
             SimpleNamespace(append=out.append))
    assert out[0]["planning"].keys() == {"milestones", "shortcut", "plan_ms", "vision_start_ms"}
    assert "A3" not in json.dumps(out) and "private goal" not in json.dumps(out)


@pytest.mark.parametrize("plan_s,load_s,ask_s,expected", [
    (105, 0, 0, ["plan"]), (60, 45, 0, ["plan", "load"]), (45, 34, 27, ["plan", "load", "ask"]),
])
def test_whole_step_deadline_suppresses_late_decision(plan_s, load_s, ask_s, expected):
    now = [10]
    calls = []

    def plan(*args):
        calls.append("plan")
        now[0] += plan_s
        return HINT

    def start():
        calls.append("load")
        now[0] += load_s
        return ask

    def ask(body):
        calls.append("ask")
        now[0] += ask_s
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"wait"}'}}]}

    decide = Route(plan, start, lite=True, clock=lambda: now[0])
    with pytest.raises(TimeoutError):
        decide("task", PNG.getvalue(), [])
    assert calls == expected and decide.trace.events == []
    with pytest.raises(ValueError):
        decide("task", PNG.getvalue(), [])
    assert calls == expected


@pytest.mark.parametrize("reply,stage", [
    ({"choices": [{"finish_reason": "length"}]}, "generation_limit"),
    ({"choices": [{"finish_reason": "stop", "message": {"content": "invalid"}}]}, "visual_response"),
    ({"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"type","text":"\\n"}'}}]},
     "validate_type"),
    ({"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"private data"}'}}]},
     "validate_action"),
])
def test_diagnosis_uses_only_a_fixed_failure_stage(reply, stage):
    decide = Route(lambda *_: HINT, lambda: lambda _: reply, lite=True)
    with pytest.raises(ValueError):
        decide("task", PNG.getvalue(), [])
    assert decide.stage == stage
    assert not decide.trace.events


def test_route_decoder_does_not_request_out_of_range_points():
    bodies = []
    def ask(body):
        bodies.append(body)
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"done"}'}}]}
    decide = Route(lambda *_: HINT, lambda: ask, lite=True)
    decide("task", PNG.getvalue(), [])
    assert bodies[0]["max_tokens"] == 256
    options = bodies[0]["response_format"]["json_schema"]["schema"]["oneOf"]
    for item in options:
        fields = item["properties"]
        if "coordinate" in fields:
            assert fields["coordinate"]["items"] == dict(type="integer", minimum=0, maximum=999)
        if "text" in fields:
            assert fields["text"] == dict(type="string", minLength=1, maxLength=128)


@pytest.mark.parametrize("error,expected", [
    ("unexpected local HTTP 500", "vision_http_500"),
    ("lost private listener", "vision_listener"),
    ("private content", "vision_request"),
    ("unexpected local HTTP 500 private content", "vision_request"),
])
def test_fixed_request_error_names_only(error, expected):
    def fail(_):
        raise RuntimeError(error)
    decide = Route(lambda *_: HINT, lambda: fail, lite=True)
    with pytest.raises(RuntimeError):
        decide("goal", PNG.getvalue(), [])
    assert decide.stage == expected
