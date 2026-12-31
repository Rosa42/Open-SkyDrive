"""Only the browser scorer knows which page links its text to the input."""

import json
from pathlib import Path


def test_paired_visible_outcomes_and_stop_conditions():
    rows = json.loads(Path(__file__).with_name("field-results.json").read_bytes())
    assert len(rows) == 8
    cases = {(r["alt"], r["intervention"], r["bound"]): r for r in rows}
    assert len(cases) == 8
    assert len({r["initial"] for r in rows}) == 2
    for alt in (False, True):
        group = [r for r in rows if r["alt"] == alt]
        assert len({r["initial"] for r in group}) == 1
        assert all(cases[alt, k, True]["success"] for k in (False, True))
        assert not cases[alt, False, False]["success"]
        enhanced = cases[alt, True, False]
        assert enhanced["offered"] and enhanced["selected_candidate"]
        assert enhanced["decisions"][0]["next_view"]["changed"] == 0
        assert enhanced["observations"][0]["target_focus"] is False
        assert enhanced["observations"][1]["target_focus"] is True
        assert enhanced["observations"][2]["action"] == "type" and enhanced["observations"][2]["entered"]
        assert not cases[alt, True, True]["offered"]
    immediate = explicit = 0
    for row in rows:
        steps = row["observations"]
        assert 1 <= len(steps) == len(row["decisions"]) <= 8
        assert all(s["other_blank"] for s in steps)
        assert row["success"] == steps[-1]["entered"]
        for i, (s, e) in enumerate(zip(steps, row["decisions"], strict=True)):
            if s["action"] == "type":
                assert i > 0 and steps[i - 1]["target_focus"] and e["focus"] and s["entered"]
        if row["success"] and row["intervention"]:
            first = next(i for i, s in enumerate(steps) if s["entered"])
            explicit += int(steps[-1]["action"] == "terminate")
            immediate += int(first + 1 < len(steps) and steps[first + 1]["action"] == "terminate")
    assert explicit == 3 and immediate == 2
