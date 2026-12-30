"""Synthetic icon groups with independent captions, glyphs and outline changes."""

import json

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import toggle_icon
else:
    import toggle_icon


def sample(lit=(1,), *, n=9, count=4, inner=True, vertical=False, invert=False):
    image = np.full((540, 570, 3), 34, np.uint8)
    state = dict(stream="example", epoch=5, seq=n, ms=n * 100.0, objects=[])
    group = list(range(count))
    layout = dict(groups=[group], controls=[])
    for i in group:
        l, t = (152, 50 + i * 113) if vertical else (54 + i * 116, 142)
        x, y = l + 36, t + 36
        box = [l, t, l + 72, t + 72]
        text = f"Item {i}"
        border = 218 if i in lit else 67
        cv.rectangle(image, (l, t), (l + 71, t + 71), (border,) * 3, 2)
        cv.ellipse(image, (x, y), (17, 13), i * 35, 0, 360, (193,) * 3, 3)
        inner_target = i == 0 and inner
        region = [x - 20, y - 16, x + 21, y + 17] if inner_target else box.copy()
        caption = [x - 23, t + 75, x + 23, t + 90]
        state["objects"].extend(
            [
                dict(
                    id=i + 1,
                    text="",
                    box=region,
                    since=0,
                    velocity=[0, 0],
                    status="tracked",
                    evidence={},
                ),
                dict(
                    id=100 + i,
                    text=text,
                    box=caption,
                    since=0,
                    status="observed",
                    evidence=dict(text=dict(seq=n - 1, ms=(n - 1) * 100.0)),
                ),
            ]
        )
        layout["controls"].append(
            dict(
                id=None if inner_target else i + 1,
                box=box,
                score=0.85,
                group=0,
                selected=None,
                siblings=[j for j in group if j != i],
                text=text,
                text_ids=[100 + i],
                caption_source="adjacent",
            )
        )
    return (255 - image if invert else image), state, layout


def read(args):
    return toggle_icon.inspect(*args, "item 0")


@pytest.mark.parametrize("kwargs", [{}, {"inner": False}, {"vertical": True, "invert": True}, {"count": 2}])
def test_onset_matches_independent_neighbour_and_keeps_the_other_glyphs(kwargs):
    before = read(sample(**kwargs))
    after = read(sample((0, 1), n=14, **kwargs))
    assert before and before["id"] == 1 and before["selected"] is False
    assert after and after["selected"] is True
    assert before["group"] == after["group"]
    assert toggle_icon.changed(json.loads(json.dumps(before)), after)
    assert not toggle_icon.changed(after, before)


@pytest.mark.parametrize(
    "fault",
    [
        "caption_target",
        "stale",
        "mixed",
        "competing_text",
        "duplicate",
        "missing_peer",
        "missing_label",
        "not_external",
        "low_score",
        "fresh_track",
        "moving",
        "ambiguous",
        "partial_edge",
        "no_reference",
        "no_glyph",
        "wrong_contour",
        "reset",
        "duplicate_control",
        "ambiguous_status",
        "disabled",
    ],
)
def test_insufficient_or_ambiguous_binding_is_not_an_observation(fault):
    p, s, layout = sample()
    visual, caption = s["objects"][:2]
    control = layout["controls"][0]
    x, y, r, b = control["box"]
    if fault == "caption_target":
        control["id"] = caption["id"]
    elif fault == "stale":
        s["ms"] += 1800
    elif fault == "mixed":
        caption["evidence"]["text"] = dict(seq=4, ms=400.0)
    elif fault == "competing_text":
        s["objects"].append(dict(caption, id=401, text="Other"))
    elif fault == "duplicate":
        s["objects"].append(dict(caption, id=401))
        control["text_ids"].append(401)
    elif fault == "missing_peer":
        layout["controls"].pop()
    elif fault == "missing_label":
        layout["controls"][2]["text_ids"] = []
    elif fault == "not_external":
        control["caption_source"] = "inside"
    elif fault == "low_score":
        control["score"] = 0.45
    elif fault == "fresh_track":
        visual["since"] = s["seq"]
    elif fault == "moving":
        visual["velocity"] = [8, -5]
    elif fault == "ambiguous":
        s["objects"].append(dict(visual, id=401))
    elif fault == "partial_edge":
        p[y - 2 : y + 4, x + 10 : r - 10] = 232
    elif fault == "no_reference":
        p = sample(())[0]
    elif fault == "no_glyph":
        p[y + 6 : b - 6, x + 6 : r - 6] = 34
    elif fault == "wrong_contour":
        visual["box"] = [x + 1, y + 1, x + 18, y + 18]
    elif fault == "reset":
        s["reset"] = "time_gap"
    elif fault == "duplicate_control":
        layout["controls"][2]["text"] = control["text"]
    elif fault == "ambiguous_status":
        visual["status"] = "ambiguous"
    elif fault == "disabled":
        visual["disabled"] = True
    assert read((p, s, layout)) is None


@pytest.mark.parametrize(
    "fault",
    [
        "unchanged",
        "other_off",
        "other_on",
        "new_glyph",
        "other_glyph",
        "new_surface",
        "old_sample",
        "wrong_highlight",
        "relocated",
        "other_site",
        "missing",
    ],
)
def test_readback_rejects_exclusive_selection_and_unrelated_changes(fault):
    before = read(sample())
    p, s, a = sample((0, 1), n=14)
    if fault == "unchanged":
        p = sample()[0]
    elif fault == "other_off":
        p = sample((0,))[0]
    elif fault == "other_on":
        p = sample((0, 1, 2))[0]
    elif fault in ("new_glyph", "other_glyph"):
        x, y, r, b = a["controls"][0 if fault == "new_glyph" else 2]["box"]
        cv.rectangle(p, (x + 17, y + 17), (r - 17, b - 17), (194,) * 3, -1)
    elif fault == "new_surface":
        s["epoch"] += 1
    elif fault == "old_sample":
        for o in s["objects"]:
            if o["text"]:
                o["evidence"]["text"] = dict(seq=9, ms=900.0)
    elif fault == "wrong_highlight":
        x, y, r, b = a["controls"][0]["box"]
        cv.rectangle(p, (x, y), (r - 1, b - 1), (34, 225, 34), 2)
    elif fault == "relocated":
        p, s, a = sample((0, 1), n=14, vertical=True)
    now = read((p, s, a))
    if fault == "other_site":
        now = toggle_icon.inspect(p, s, a, "Item 1")
    if fault == "missing":
        now = None
    assert not toggle_icon.changed(before, now)


def test_retired_duplicate_needs_exact_coincident_new_caption_and_an_older_stamp():
    p, s, a = sample()
    o = s["objects"][1]
    l, t, r, b = o["box"]
    s["objects"].append(
        dict(
            o,
            id=410,
            box=[l + 1, t + 1, r - 1, b - 1],
            evidence=dict(text=dict(seq=3, ms=300.0)),
        )
    )
    a["controls"][0]["text_ids"].append(410)
    assert read((p, s, a))["id"] == 1
    s["objects"][-1]["box"][0] += 30
    assert read((p, s, a)) is None


def test_inner_binding_rejects_two_pictograms_inside_one_tracker_box():
    p, s, a = sample()
    x, y, r, b = a["controls"][0]["box"]
    p[y + 6 : b - 6, x + 6 : r - 6] = 34
    cv.rectangle(p, (x + 18, y + 22), (x + 28, y + 50), (208,) * 3, -1)
    cv.rectangle(p, (r - 28, y + 22), (r - 18, y + 50), (208,) * 3, -1)
    assert read((p, s, a)) is None


def test_a_changed_peer_pictogram_with_equal_geometry_is_not_proof():
    first = read(sample())
    p, s, a = sample((0, 1), n=14)
    x, y, r, b = a["controls"][1]["box"]
    patch = p[y + 6 : b - 6, x + 6 : r - 6]
    patch[patch[:, :, 0] > 120] = [211, 57, 166]
    assert not toggle_icon.changed(first, read((p, s, a)))


def test_reject_inconsistent_group_data():
    first = read(sample())
    last = read(sample((0, 1), n=14))
    last["group"].pop()
    assert not toggle_icon.changed(first, last)
