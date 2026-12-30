"""Regression cases for OCR padding around an otherwise unchanged two-part caption."""

from types import SimpleNamespace
import numpy as np
import pytest
from holding_rows import HoldingRows


def check(problem):
    hist = HoldingRows()
    image = np.full((120, 320, 3), 22, np.uint8)
    state = dict(stream="screen", epoch=1, seq=3, ms=130, phase="quiet")
    raw = [dict(text="Playing /", box=[19, 11, 115, 49]), dict(text="Aster", box=[113, 11, 200, 49])]
    accepted = [
        dict(o, id=i + 2, status="observed", evidence=dict(text=dict(seq=3, ms=130))) for i, o in enumerate(raw)
    ]
    accepted[1]["box"] = [121, 12, 199, 47]
    if problem == "other_text":
        accepted[1]["text"] = "Amber"
    if problem == "duplicate_word":
        accepted[0]["text"] = raw[0]["text"] = "Aster"
    if problem == "duplicate_id":
        accepted[1]["id"] = 2
    if problem == "moved":
        accepted[1]["box"] = [109, 12, 196, 46]
    if problem == "clipped":
        accepted[1]["box"] = [140, 12, 199, 47]
    if problem == "neither_direct":
        accepted[0]["box"] = [24, 16, 113, 44]
    if problem == "inside":
        accepted[1]["box"] = [114, 12, 199, 47]
    if problem == "missing":
        raw.pop()
    if problem == "unaccepted":
        raw.append(dict(text="Hold", box=[213, 12, 285, 42]))
    if problem == "side_by_side":
        accepted[0]["box"] = raw[0]["box"] = [7, 54, 107, 87]
    hist.update(state, image, None)
    sample = SimpleNamespace(stream="screen", epoch=1, seq=3, ms=130, image=image.copy())
    if problem == "blink":
        image[42, 114, 0] += 1
    state = dict(state, seq=4, ms=190)
    hist.update(state, image, (sample, accepted, raw))
    return hist.read(state, (5, 4, 310, 100), None if problem == "guide" else 3)


def test_keep_both_direct_and_padded_crops_in_the_same_caption():
    rows = check("")
    assert rows
    assert rows[0][1][1][1] == (121, 12, 199, 47) and rows[0][2][1][0] == (113, 11, 200, 49)


@pytest.mark.parametrize(
    "problem",
    [
        "other_text",
        "duplicate_word",
        "duplicate_id",
        "moved",
        "clipped",
        "neither_direct",
        "inside",
        "missing",
        "unaccepted",
        "side_by_side",
        "blink",
        "guide",
    ],
)
def test_never_resolve_uncertain_or_conflicting_geometry(problem):
    assert not check(problem)
