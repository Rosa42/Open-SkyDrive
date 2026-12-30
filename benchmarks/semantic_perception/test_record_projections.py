"""A projected caption and its direct OCR evidence are one field, not two."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from freefall.perception.records import analyze_records
from freefall.perception.moving_text import MovingText

if __package__:
    from .test_records import choices
else:
    from test_records import choices


def projected(n=1, *, tight=True, vertical=False):
    image, state = choices(vertical)
    for i in range(n):
        parent, direct = state["objects"][2 * i : 2 * i + 2]
        stamp = direct["evidence"]["text"]
        row = dict(text=direct["text"], box=direct["box"].copy(), confidence=0.94)
        parent.update(
            text=row["text"],
            text_rows=[row],
            evidence=dict(text=stamp.copy(), moving_text=stamp.copy()),
        )
        if tight:
            l, t, r, b = direct["box"]
            direct.update(status="tracked", box=[l + 2, t + 2, r - 2, b - 2])
        parent["text_projection"] = dict(
            stream=state["stream"],
            epoch=state["epoch"],
            frame=state["seq"],
            owner=parent["id"],
            sample=stamp.copy(),
            child=direct["id"] if tight else row["box"].copy(),
        )
    return image, state


@pytest.mark.parametrize("tight,vertical,n", [(True, False, 1), (False, True, 1), (True, True, 2), (False, False, 3)])
def test_duplicate_paint_keeps_the_live_control_and_only_the_direct_line(tight, vertical, n):
    image, state = projected(n, tight=tight, vertical=vertical)
    state["objects"].reverse()
    before, pixels = deepcopy(state), image.copy()
    result = analyze_records(image, state)
    assert state == before and np.array_equal(pixels, image)
    assert result == analyze_records(*choices(vertical))
    assert result["kind"] == "options" and result["stable"] and result["complete"]
    for i, option in enumerate(result["options"]):
        assert option["id"] == 10 + i and option["text_ids"] == [101 + 2 * i]
        assert option["sources"] == [dict(id=101 + 2 * i, seq=5, ms=150)]


@pytest.mark.parametrize(
    "fault",
    [
        "not_projected",
        "other_caption",
        "different_case",
        "different_line",
        "extra_line",
        "another_reading",
        "different_position",
        "nearby",
        "low_confidence",
        "missing_stamp",
        "direct_seq",
        "direct_time",
        "mixed_stamp",
        "visual",
        "future",
        "too_old",
        "expired",
        "reset",
        "new_track",
        "moving_parent",
        "moving_child",
        "competing_parent",
        "projection_child",
        "other_source",
        "direct_parent",
        "previous_frame",
        "previous_epoch",
        "previous_owner",
        "previous_sample",
        "other_child",
        "relocated",
    ],
)
def test_an_unproven_projection_cannot_suppress_an_extra_field(fault):
    image, state = projected()
    parent, direct = state["objects"][:2]
    row = parent["text_rows"][0]
    if fault == "not_projected":
        parent["evidence"].pop("moving_text")
    if fault == "other_caption":
        direct["text"] += "!"
    if fault == "different_case":
        row["text"] = row["text"].swapcase()
    if fault == "different_line":
        parent["text"] = "Another"
    if fault == "extra_line":
        parent["text_rows"].append(deepcopy(row))
    if fault == "another_reading":
        state["objects"].append(dict(deepcopy(direct), id=555))
    if fault == "different_position":
        row["box"] = parent["box"].copy()
    if fault == "nearby":
        row["box"] = [v + 9 if i % 2 == 0 else v for i, v in enumerate(row["box"])]
    if fault == "low_confidence":
        row["confidence"] = 0.51
    if fault == "missing_stamp":
        direct.pop("evidence")
    if fault == "direct_seq":
        direct["evidence"]["text"]["seq"] += 1
    if fault == "direct_time":
        direct["evidence"]["text"]["ms"] += 1
    if fault == "mixed_stamp":
        parent["evidence"]["text"]["seq"] += 1
    if fault == "visual":
        direct["evidence"]["visual"] = {}
    if fault == "future":
        for item in (parent, direct):
            for stamp in item["evidence"].values():
                stamp["ms"] = 360
    if fault == "too_old":
        state.update(ms=1560, expires_ms=1650)
    if fault == "expired":
        state["expires_ms"] = 235
    if fault == "reset":
        state["reset"] = "resize"
    if fault == "new_track":
        direct["since"] = 6
    if fault == "moving_parent":
        parent["status"] = "moved"
    if fault == "moving_child":
        direct["status"] = "moved"
    if fault == "competing_parent":
        state["objects"].append(dict(deepcopy(parent), id=563))
    if fault == "projection_child":
        direct["evidence"]["moving_text"] = dict(seq=5, ms=150)
    if fault == "other_source":
        direct["evidence"]["text"]["stream"] = "other"
    if fault == "direct_parent":
        del parent["text_projection"]
    if fault == "previous_frame":
        parent["text_projection"]["frame"] -= 1
    if fault == "previous_epoch":
        parent["text_projection"]["epoch"] -= 1
    if fault == "previous_owner":
        parent["text_projection"]["owner"] = 33
    if fault == "previous_sample":
        parent["text_projection"]["sample"]["seq"] -= 1
    if fault == "other_child":
        parent["text_projection"]["child"] = 31
    if fault == "relocated":
        parent["evidence"]["relocated_text"] = dict(seq=5, ms=150)
    result = analyze_records(image, state)
    assert result["kind"] == "unknown" and result["ambiguous"]
    assert not result["options"] and not result["records"]


@pytest.mark.parametrize("tight", [False, True])
def test_a_real_projection_marks_only_the_text_it_supplied_in_this_frame(tight):
    image, state = projected(tight=tight)
    parent, child = state["objects"][:2]
    line = parent["text_rows"][0]
    marker = parent.pop("text_projection")
    prior = [a - 3 if i % 2 == 0 else a for i, a in enumerate(parent["box"])]
    old_line = [a - 3 if i % 2 == 0 else a for i, a in enumerate(line["box"])]
    regions = [(parent["id"], prior)]
    if tight:
        regions.append((child["id"], [a - 3 if i % 2 == 0 else a for i, a in enumerate(child["box"])]))
    else:
        marker["child"] = old_line
    sample = SimpleNamespace(
        stream="v", epoch=2, seq=5, ms=150, regions=regions, image=np.roll(image, -3, axis=1)
    )
    mm = MovingText()
    visible = {o["id"]: o for o in state["objects"]}
    parent.update(text="", evidence={})
    del parent["text_rows"]
    assert mm.annotate(sample, [dict(line, box=old_line)], image, visible, state) == 1
    assert mm.enrich(image, visible, state) == 1
    assert parent.get("text_projection") == marker
    if tight:
        assert analyze_records(image, state)["kind"] == "options"
    else:
        # The untracked direct box differs from the captured OCR site.
        assert analyze_records(image, state)["kind"] == "unknown"
    # Same visible caption and even the same timestamp. An independent parent
    # must not inherit a marker from the previous enrich call.
    parent["evidence"] = dict(text=child["evidence"]["text"].copy())
    state.update(seq=9, ms=260)
    assert mm.enrich(image, visible, state) == 1
    assert "text_projection" not in parent
    assert analyze_records(image, state)["kind"] == "unknown"
