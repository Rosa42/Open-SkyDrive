import json

from PIL import ImageDraw

from field_regions import FieldTrial, adjacent
from test_visible_policy import CLICK, GOAL, LINE, START, STOP, frame
from test_visual_delta import canvas


def test_unique_empty_box_or_nothing():
    pic = canvas(highlight=False)
    box = adjacent(pic, LINE["box"])
    assert box is not None
    a, b, c, d = box
    assert 140 < (a + c) / 2 < 220 and 53 < (b + d) / 2 < 70
    assert adjacent(pic, [210, 112, 299, 142]) is None
    ImageDraw.Draw(pic).rectangle((48, 50, 295, 61), fill="black")
    assert adjacent(pic, LINE["box"]) is None


def test_new_choice_is_declared_once_and_does_not_imply_focus():
    seen = []
    answers = iter([CLICK, dict(CLICK, target="f1"), STOP])

    def plan(req):
        seen.append(req.context)
        return json.dumps(next(answers))

    p = FieldTrial(lambda _: [LINE], plan, None)
    first = p(GOAL, START, [])
    second = p(GOAL, START, [first])
    assert second["coordinate"][1] > first["coordinate"][1] + 10
    p(GOAL, START, [first, second])
    assert seen[1]["controls"][0]["id"] == "f1" and "candidate" in seen[1]["controls"][0]
    assert all(s["focus_label"] is None for s in seen)
    assert not any(c["id"] == "f1" for c in seen[2]["controls"])


def test_changed_screen_and_user_stop_are_honoured():
    for changed in [False, True]:
        seen = []

        def plan(req, seen=seen):
            seen.append(req.context)
            return json.dumps(CLICK if len(seen) == 1 else STOP)

        p = FieldTrial(lambda _: [LINE], plan, None)
        first = p(GOAL, START, [])
        next_pic = canvas(highlight=False)
        if changed:
            next_pic.putpixel((0, 0), (12, 13, 14))
        assert p(GOAL, frame(next_pic), [first]) == {"action": "terminate"}
        assert any(c["id"] == "f1" for c in seen[1]["controls"]) is (not changed)
