import json
from PIL import ImageChops

import transition_pair as p


def test_same_observable_but_two_targets():
    groups = list(p.windows())
    assert len(groups) == 4
    for a, b, static, reverse in groups:
        assert a.goal == b.goal and a.count == b.count > 0
        assert ImageChops.difference(a.now, b.now).getbbox() is None
        assert ImageChops.difference(a.old, b.old).getbbox()
        assert p.key(a, False) == p.key(b, False)
        assert p.key(a, True) != p.key(b, True)
        assert p.grade(a, p.center(b)) == "miss"
        assert p.grade(a, p.center(a)) == "hit"
        assert p.grade(static, p.center(static)) == "refused"
        assert p.grade(reverse, p.center(reverse)) == "false_click"
        assert p.grade(static, None) == "abstain"


def test_identical_inputs_consume_one_call_only_and_hide_target():
    sizes = []
    def ask(body):
        text = json.dumps(body)
        assert "expected_box" not in text and "false_click" not in text
        sizes.append(text.count("data:image/png"))
        return {"choices": [{"finish_reason": "stop", "message": {"content": '{"action":"refuse","coordinate":[]}'}}]}
    report = p.evaluate(ask)
    assert sorted(sizes) == [1]*12 + [2]*16
    assert report["pair"]["correct"] == report["counts"]["correct"] == 8
    assert report["diff"]["correct"] == 12 and report["diff"]["both"] == 4
