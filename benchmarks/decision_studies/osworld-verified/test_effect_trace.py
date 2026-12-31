import json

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
