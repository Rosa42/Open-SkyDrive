from io import BytesIO
import json

import pytest
from PIL import Image, PngImagePlugin

from owl_policy import Policy, action


def frame(color="white", size=(1920, 1080)):
    meta = PngImagePlugin.PngInfo()
    meta.add_text("private", "other-task")
    buf = BytesIO()
    Image.new("RGB", size, color).save(buf, format="PNG", pnginfo=meta)
    return buf.getvalue()


def answer(body):
    return dict(choices=[dict(finish_reason="stop", message={"content": json.dumps(body)})])


CLICK = dict(action="left_click", coordinate=[500, 250])
PNG = frame()


@pytest.mark.parametrize("lite,expected", [
    (False, dict(action="click", x=960, y=270)), (True, dict(action="click", coordinate=[500, 250])),
])
def test_mapping(lite, expected):
    assert action(CLICK, lite) == expected
    assert action(dict(action="key", key="ctrl+s"), lite) == dict(action="key", keys=["ctrl", "s"])
    assert action(dict(action="done"), lite) == dict(action="terminate" if lite else "done")
    assert action(dict(action="wait"), lite) == dict(action="screenshot" if lite else "wait")


@pytest.mark.parametrize("bad", [
    dict(action="key", key="ctrl+alt+t"), dict(action="key", key="alt+f2"), dict(action="type", text="a\nb"),
    dict(action="type", text="x"*129), dict(action="type", text=""), dict(action="click"),
    dict(action="left_click", coordinate=[1000, 500]), dict(action="left_click", coordinate=[False, 15]),
    dict(action="done", text="extra"), dict(action="shell"), dict(action="infeasible"), [CLICK, CLICK],
])
def test_invalid(bad):
    for lite in (True, False):
        with pytest.raises(ValueError):
            action(bad, lite)


def test_repeated_visual_state_retains_no_command_across_tasks():
    policy = Policy(lambda body: answer(CLICK), lite=True)
    first = policy("Find entry", PNG, [])
    second = policy("Find entry", PNG, [first])
    assert second == {"action": "screenshot"}
    assert policy("Find entry", PNG, [first, second]) == {"action": "terminate"}
    assert policy("Different task", PNG, []) == first
    assert policy("Different task", frame("gray"), [first]) == first


def test_history_bound_and_no_control_leakage():
    payloads = []
    history = [dict(action="type", text="other-task")] + [dict(action="wait")] * 5
    policy = Policy(lambda data: payloads.append(data) or answer(CLICK))
    assert policy("Target", PNG, history)["action"] == "click"
    assert "other-task" not in json.dumps(payloads[0])
    assert "Target" in json.dumps(payloads[0])
    assert history[0]["text"] == "other-task"
    with pytest.raises(ValueError):
        policy("Target", frame(size=(1920, 900)), history)


@pytest.mark.parametrize("lite", [True, False])
def test_history_uses_the_same_units_as_the_proposal(lite):
    items = [dict(action="left_click", coordinate=[917, 879]), dict(action="key", key="ctrl+s"),
             dict(action="wait")]
    received = []
    decide = Policy(lambda body: received.append(body) or answer(CLICK), lite=lite)
    decide("Task", PNG, [action(x, lite) for x in items])
    query = json.loads(received[0]["messages"][-1]["content"][-1]["text"])
    assert query["previous_actions"] == items


def test_cursor_sized_change_cannot_trigger_repeated_input():
    policy = Policy(lambda body: answer(CLICK), lite=True)
    first = policy("Task", PNG, [])
    im = Image.open(BytesIO(PNG))
    im.paste("black", (0, 0, 16, 24))
    buf = BytesIO()
    im.save(buf, format="PNG")
    assert policy("Task", buf.getvalue(), [first]) == {"action": "screenshot"}


def test_malformed_is_not_a_terminal_decision():
    policy = Policy(lambda data: answer(dict(action="infeasible")))
    with pytest.raises(ValueError):
        policy("Target", PNG, [])
