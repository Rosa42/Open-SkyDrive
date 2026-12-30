from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import edit_steps
    from .test_stepper import panel, SCOPE
else:
    import edit_steps
    from test_stepper import panel, SCOPE


def setup_editor(request):
    plan = edit_steps.extract(SCOPE + " Click Apply after each edit.")
    edits = edit_steps.Edits(plan, lambda **kw: None)
    voice = SimpleNamespace(ready=True, sentences=[SimpleNamespace(text=request, id=42, final=True, end_ms=370)])

    def tick(seq, value=2):
        case = panel(value, seq=seq)
        layout = case["layout"]
        layout["paragraphs"] = [dict(text=request)]
        layout["controls"].append(dict(id=7, text="Apply", score=0.95, group=None, box=[300, 40, 345, 110]))
        for item in layout["controls"]:
            item["selected"] = None
        with patch.object(edit_steps, "analyze_controls", return_value=layout):
            return edits.observe(None, case["state"], voice)

    return edits, tick


@pytest.mark.parametrize("request_text,goal", [("Make the badge larger.", 3), ("Set the badge size to 4.", 4)])
def test_each_step_needs_dispatch_and_a_new_reading(request_text, goal):
    edits, tick = setup_editor(request_text)
    assert not tick(8)
    action = tick(9)
    assert action["action"] == "adjust" and action["target"] == 4
    assert action["stepper"]["goal"] == goal
    edits.receipt(action)
    assert not tick(10) and not tick(11)
    assert not tick(12, 5) and not tick(13, 5)
    assert not tick(14, 3)
    action = tick(15, 3)
    if goal == 4:
        assert action["action"] == "adjust" and action["stepper"]["current"] == 3
        edits.receipt(action)
        assert not tick(16, 4)  # OCR still sampled on the dispatch frame.
        assert not tick(17, 4)
        action = tick(18, 4)
    assert action["action"] == "confirm" and action["target"] == 7
    edits.receipt(action)
    assert not tick(19, goal) and not tick(20, goal)
