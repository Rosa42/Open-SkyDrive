import json
from io import BytesIO

import pytest
from PIL import Image

from progress_feedback import view, progress


def observation(count):
    return {"changed": count, "near_click": min(count, 2), "area": 9409}


def event(count, source="model"):
    return dict(source=source, proposed="left_click", selected="wait" if source != "model" else "left_click",
                next_view=None if count is None else observation(count))


@pytest.mark.parametrize("count, label", [
    (0, "unchanged"), (1, "small"), (1024, "small"), (1025, "changed"), (1920*1080, "changed"),
])
def test_boundary_is_a_measurement_not_an_authorization(count, label):
    item = view(event(count))
    assert item == dict(action="left_click", display=label, changed_pixels=count,
                        near_click_changed=min(count, 2), repeat_blocked=False)


def test_none_is_not_zero_and_projection_is_bounded():
    items = [event(100_000)] * 3 + [event(2), event(None), event(0, "repeat_guard")]
    before = json.dumps(items)
    data = progress(items, 8)
    assert data["steps_left_including_now"] == 2 and len(data["recent"]) == 3
    assert data["recent"][1]["display"] == "unobserved" and "changed_pixels" not in data["recent"][1]
    assert data["recent"][-1]["repeat_blocked"] and "100000" not in json.dumps(data)
    assert json.dumps(items) == before


@pytest.mark.parametrize("limit", [False, -1, 0, 1, 31, 2.5])
def test_no_extra_budget(limit):
    with pytest.raises(ValueError):
        progress([event(None)], limit)


def test_policy_compares_same_frames_without_changing_the_guard_or_sending_future_data():
    from owl_policy import Policy
    buf = BytesIO()
    Image.new("RGB", (1920, 1080), "gray").save(buf, format="PNG")
    png = buf.getvalue()
    click = {"action": "left_click", "coordinate": [500, 500]}

    def collect(budget):
        history, payloads = [], []

        def ask(body):
            payloads.append(body)
            return dict(choices=[dict(finish_reason="stop", message={"content": json.dumps(click)})])

        policy = Policy(ask, lite=True, feedback_steps=budget)
        for _ in range(3):
            history.append(policy("test", png, list(history)))
        assert [a["action"] for a in history] == ["click", "screenshot", "terminate"]
        policy("new task", png, [])
        return payloads

    control, experiment = collect(None), collect(8)
    for a, b in zip(control, experiment, strict=True):
        assert a["response_format"] == b["response_format"]
        assert a["messages"][1]["content"][0] == b["messages"][1]["content"][0]
        left, right = [json.loads(p["messages"][1]["content"][1]["text"]) for p in (a, b)]
        assert left == {k: v for k, v in right.items() if k != "progress"}
    logs = [json.loads(p["messages"][1]["content"][1]["text"])["progress"] for p in experiment]
    assert [d["steps_left_including_now"] for d in logs] == [8, 7, 6, 8]
    assert logs[0]["recent"] == logs[-1]["recent"] == []
    assert logs[1]["recent"][0]["display"] == "unchanged"
    assert logs[2]["recent"][-1]["repeat_blocked"] is True
