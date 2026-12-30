"""Synthetic controls for checking independent registration of the same interior."""

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import slot_selection as select
else:
    import slot_selection as select


def control(fault=None, border="square", turn=0):
    paper = np.full((330, 610, 3), 38, np.uint8)
    members = []
    for i, ink in enumerate(((83, 81, 29), (18, 147, 188), (165, 83, 136))):
        x, y = 155 + i * 136, 150
        members.append((x - 40, y - 40, x + 40, y + 40))
        cv.circle(paper, (x, y), 39, (14, 25, 9), -1, cv.LINE_AA)
        cv.circle(paper, (x, y), 35, ink, -1, cv.LINE_AA)
        cv.putText(paper, chr(83 + i), (x - 19, y + 16), cv.FONT_HERSHEY_DUPLEX, 1.54, (243, 225, 209), 3, cv.LINE_AA)
    if fault == "duplicate":
        paper[110:190, 251:331] = paper[110:190, 115:195]
    new = paper.copy()
    x, y = 155 + 6 * int(fault == "displaced"), 150
    a = 291 if fault == "wrong" else 155
    radius = 36 if fault == "unscaled" else 42
    mask = np.zeros(paper.shape[:2], np.uint8)
    cv.circle(mask, (x, y), radius, 255, -1, cv.LINE_AA)
    layer = paper.copy()
    layer[y - radius : y + radius, x - radius : x + radius] = cv.resize(
        paper[y - 36 : y + 36, a - 36 : a + 36], (2 * radius, 2 * radius)
    )
    new[mask > 128] = layer[mask > 128]
    if fault == "damaged":
        new[y - 11 : y + 9, x - 13 : x + 9] = 0
    if fault != "missing":
        if border == "square":
            cv.rectangle(new, (x - 51, y - 51), (x + 50, y + 50), (245, 243, 238), 3)
        elif border == "cut":
            edge = np.array([[-51, -34], [-34, -51], [34, -51], [51, -34], [51, 34], [34, 51], [-34, 51], [-51, 34]])
            cv.polylines(new, [edge + (x, y)], True, (240, 217, 235), 3, cv.LINE_AA)
    if fault == "other":
        cv.rectangle(new, (240, 99), (341, 200), (245, 243, 238), 4)
    if fault == "new":
        new[110:190, 480:560] = paper[110:190, 115:195]
    if fault == "moved":
        new[110:190, 251:331] = paper[110:190, 387:467]
    for _ in range(turn):
        width = paper.shape[1]
        paper, new = np.rot90(paper).copy(), np.rot90(new).copy()
        members = [(t, width - r, b, width - l) for l, t, r, b in members]
    return paper, new, members


@pytest.mark.parametrize("border,turn", [("square", 0), ("cut", 1)])
def test_new_frame_can_preserve_a_padded_interior(border, turn):
    paper, new, members = control(border=border, turn=turn)
    outline = select._outline(paper, new, members[0])
    assert outline and select._identities(paper, new, members, 0)
    assert select.observe(paper, paper, new, members, 0) == outline


@pytest.mark.parametrize(
    "fault", ["duplicate", "wrong", "displaced", "unscaled", "missing", "damaged", "other", "new", "moved"]
)
def test_no_repair_from_a_border_alone(fault):
    paper, new, members = control(fault)
    assert not select.observe(paper, paper, new, members, 0)


@pytest.mark.parametrize("mode", ["single", "offaxis", "nested", "onechannel", "missing", "clipped"])
def test_choose_a_unique_previous_interior_without_searching_for_the_response(mode):
    prior = np.full((260, 260, 3), 12, np.uint8)
    cv.rectangle(prior, (80, 80), (179, 179), (213, 213, 213), -1)
    if mode != "missing":
        dx = 10 if mode == "offaxis" else 0
        ink = (36, 213, 213) if mode == "onechannel" else (36, 36, 36)
        cv.rectangle(prior, (85 + dx, 85), (174 + dx, 174), ink, -1)
    if mode == "nested":
        cv.rectangle(prior, (92, 92), (167, 167), (181, 181, 181), -1)
    if mode == "clipped":
        prior[80:180, 80:105] = 213
    inset = select._inset(prior, (80, 80, 180, 180))
    assert bool(inset) == (mode == "single")


def test_stale_initial_symbol_cannot_override_the_actual_pre_click_state():
    initial, new, members = control()
    before = initial.copy()
    before[110:190, 115:195] = before[110:190, 251:331]
    assert not select.observe(initial, before, new, members, 0)


@pytest.mark.parametrize("turn", [2, 3])
def test_reversing_palette_and_member_order_keeps_the_selected_identity(turn):
    before, after, members = control(turn=turn)
    before, after, members = 255 - before, 255 - after, members[::-1]
    assert select.observe(before, before, after, members, len(members) - 1)
    assert not select.observe(before, before, after, members, 0)
