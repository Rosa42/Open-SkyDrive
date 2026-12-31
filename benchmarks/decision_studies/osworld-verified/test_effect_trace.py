import json

import pytest
from PIL import Image

from effect_trace import Trace


def screen():
    return Image.new("RGB", (1920, 1080), "white")


CLICK = dict(action="left_click", coordinate=[500, 500])
WAIT = dict(action="wait")
DONE = dict(action="done")


def test_distinguish_local_change_from_distant_activity():
    trace = Trace()
    trace.observe(screen(), [])
    trace.choose(CLICK, CLICK)
    assert trace.events[0]["next_view"] is None
    pixel = screen()
    pixel.putpixel((960, 540), (0, 0, 0))
    pixel.putpixel((10, 4), (210, 230, 255))
    trace.observe(pixel, [CLICK])
    trace.choose(CLICK, WAIT)
    assert trace.events[0]["next_view"] == dict(changed=2, near_click=1, area=97*97)
    trace.observe(pixel, [CLICK, WAIT])
    trace.choose(CLICK, DONE)
    assert trace.events[1]["next_view"] == {"changed": 0}
    assert [e["source"] for e in trace.events] == ["model", "repeat_guard", "repeat_guard"]
    assert trace.events[2]["selected"] == "done"
    assert trace.events[2]["next_view"] is None


def test_no_history_or_text_leakage_and_no_readback_on_wrong_action():
    trace = Trace()
    secret = {"action": "type", "text": "never retain"}
    trace.observe(screen(), [])
    trace.choose(secret, secret)
    trace.observe(screen(), [WAIT])
    trace.choose(DONE, DONE)
    assert trace.events[0]["next_view"] is None
    assert "never retain" not in json.dumps(trace.events)
    trace.observe(screen(), [])
    trace.choose(DONE, DONE)
    assert len(trace.events) == 1 and trace.events[0]["source"] == "model"


def test_region_clips_and_does_not_log_coordinates():
    trace = Trace()
    corner = dict(action="left_click", coordinate=[0, 0])
    trace.observe(screen(), [])
    trace.choose(corner, corner)
    trace.observe(screen(), [corner])
    assert trace.events[0]["next_view"] == dict(changed=0, near_click=0, area=49*49)
    assert "coordinate" not in json.dumps(trace.events)


def test_lite_rounds_but_verified_truncates_at_the_same_position():
    choice = {"action": "left_click", "coordinate": [501, 500]}
    after = screen()
    # 0.501 * 1920 = 961.92. Only the rounded 97x97 neighbourhood includes x=1010.
    after.putpixel((1010, 540), (0, 0, 0))
    for lite in (True, False):
        trace = Trace(lite=lite)
        trace.observe(screen(), [])
        trace.choose(choice, choice)
        trace.observe(after, [choice])
        assert trace.events[0]["next_view"] == dict(changed=1, near_click=int(lite), area=9409)


def test_equal_change_counts_do_not_prove_alternation():
    def run(values):
        trace, history = Trace(), []
        for value in values:
            frame = Image.new("RGB", (100, 100), value)
            trace.observe(frame, history)
            trace.choose(CLICK, CLICK)
            history.append(CLICK)
        return trace

    alternating = run([0, 1, 0, 1])
    changing = run([0, 1, 2, 3])
    for item in (alternating, changing):
        assert [e["next_view"]["changed"] for e in item.events[:3]] == [10000]*3
    assert alternating.events[2]["next_view"]["alternating_frames"] is True
    assert "alternating_frames" not in json.dumps(changing.events)
    assert "alternating_frames" not in json.dumps(run([1, 1, 1, 1]).events)
    assert "alternating_frames" not in json.dumps(run([0, 1, 0]).events)
    assert "alternating_frames" not in json.dumps(run([0, 1, 0, 2]).events)


@pytest.mark.parametrize("gap", [[], [WAIT]])
def test_alternation_must_not_cross_unknown_or_new_task(gap):
    trace = Trace()
    for value, history in [(0, []), (1, [CLICK]), (0, gap), (1, [CLICK])]:
        trace.observe(Image.new("RGB", (100, 100), value), history)
        trace.choose(CLICK, CLICK)
    assert "alternating_frames" not in json.dumps(trace.events)
