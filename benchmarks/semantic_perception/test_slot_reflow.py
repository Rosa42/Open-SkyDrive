"""Synthetic movable toolbars with independently measured row and placement evidence."""

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.slot_grid import measure

if __package__:
    from . import slot_reflow, slot_selection
    from .test_slot_dispatch import Placement, form, sample, state
else:
    import slot_reflow
    import slot_selection
    from test_slot_dispatch import Placement, form, sample, state


def toolbar(which, shift=0, twin=False):
    page = form(3, 5, toolbar=False)
    palette = [(138, 43, 17), (49, 154, 184), (186, 77, 163), (77, 174, 42)]
    for j, k in enumerate(which):
        x, y = 200 + (2 * j - len(which) + 1) * 26 + shift, 326
        k = 1 if twin and k == 3 else k
        cv.circle(page, (x, y), 19, palette[k], -1)
        cv.putText(page, str(k + 5), (x - 8, y + 8), cv.FONT_HERSHEY_SIMPLEX, 0.7, (12, 6, 8), 2)
    return page


def fixture():
    page = toolbar(range(4))
    grid = measure(page)
    axes = dict(
        status="observed",
        times=["09:00", "10:00", "11:00"],
        time_axis="row",
        tag_axis="col",
        tag_boxes=grid["headers"]["col"],
        time_boxes=grid["headers"]["row"],
    )
    p = Placement(sample(page), grid, axes, {i: (0, i) for i in range(4)}, 2)
    return page, grid, axes, p


def placed(original, p, index, remaining, shift=0):
    image = toolbar(remaining, shift=shift)
    for j in range(index + 1):
        l, t, u, v = p.cells[p.solution[j]]["box"]
        x, y, r, b = p.grid["members"][j]
        a, d = (l + u - r + x) // 2, (t + v - b + y) // 2
        image[d : d + b - y, a : a + r - x] = original[y:b, x:r]
    return image


def pick(p, view, axes, i, tick):
    current = sample(view, tick)
    offer = p.offer(view, state(current))
    assert offer and offer["role"] == "select" and offer["member"] == i
    p.receipt(offer, state(current))
    selected = view.copy()
    x, y, r, b = offer["box"]
    cv.circle(selected, ((x + r) // 2, (y + b) // 2), (r - x) // 2 + 2, (17, 12, 157), 4)
    activated = sample(selected, tick + 3)
    p.update(activated, measure(selected), axes)
    dst = p.offer(selected, state(activated))
    assert dst and dst["role"] == "assign" and dst["member"] == i
    p.receipt(dst, state(activated))
    return dst


def test_identity_survives_reorder_shrink_singleton_and_assignment():
    original, grid, axes, p = fixture()
    view = original
    for i, remaining in enumerate(((2, 3, 1), (3, 2), (3,), ())):
        seq = i * 10 + 1
        pick(p, view, axes, i, seq)
        view = placed(original, p, i, remaining)
        first = sample(view, seq + 6)
        current = measure(view)
        mark = [440, 300, 510, 340]
        p.update(first, current, axes, confirm=mark)
        if remaining:
            assert not p.offer(view, state(first)) and i not in p.done
        second = sample(view, seq + 8)
        p.update(second, current, axes, confirm=mark)
        assert i in p.done
        if remaining:
            offer = p.offer(view, state(second))
            assert offer and offer["member"] == i + 1
            x, _, r, _ = offer["box"]
            assert abs((x + r) // 2 - (200 + (2 * remaining.index(i + 1) - len(remaining) + 1) * 26)) <= 1
    assert p.offer(view, state(second))["role"] == "confirm"


@pytest.mark.parametrize(
    "fault",
    [
        "distractor",
        "twin",
        "missing",
        "extra",
        "duplicate",
        "translation",
        "conflict",
        "wrong_id",
        "changed_ink",
        "ambiguous",
        "bad_shape",
    ],
)
def test_survivors_reject_insufficient_or_competing_evidence(fault):
    original = toolbar(range(4), twin=fault == "twin")
    source = measure(original)
    remaining = {"missing": (1, 2), "extra": (1, 2, 3, 0), "duplicate": (1, 2, 2), "wrong_id": (0, 1, 2)}.get(
        fault, (1, 2, 3)
    )
    page = toolbar(remaining, shift=12 if fault == "translation" else 0, twin=fault == "twin")
    if fault == "distractor":
        cv.circle(page, (315, 326), 19, (45, 27, 89), -1)
    if fault == "changed_ink":
        cv.rectangle(page, (143, 311), (155, 334), (10, 10, 50), -1)
    grid = measure(page)
    if fault == "conflict":
        grid["members"][0][0] += 16
    if fault == "ambiguous":
        grid.update(members=[], member_status="ambiguous")
    if fault == "bad_shape":
        page[:, 222:] = np.roll(page[:, 222:], 11, axis=0)
    assert not slot_reflow.measure(original, source["members"], sample(page), grid, {1, 2, 3})


@pytest.mark.parametrize(
    "fault",
    ["reset", "missing", "unchanged", "shift", "occupied", "repeated", "expired", "other", "bad_stamp", "late_swap"],
)
def test_only_two_fresh_matching_observations_can_authorize_a_new_position(fault):
    original, grid, axes, p = fixture()
    dst = pick(p, original, axes, 0, 1)
    page = placed(original, p, 0, (1, 2, 3))
    first = sample(page, 7)
    view = measure(page)
    p.update(first, view, axes)
    assert not p.offer(page, state(first)) and not p.done
    seq = 7 if fault == "repeated" else 43 if fault == "expired" else 9
    if fault == "missing":
        view.update(members=[], member_status="unknown")
    if fault == "occupied":
        view["cells"][-1]["occupancy"] = "occupied"
    if fault == "shift":
        page = placed(original, p, 0, (1, 2, 3), shift=15)
    if fault == "other":
        page = placed(original, p, 0, (2, 3, 1))
    if fault == "unchanged":
        x, y, r, b = dst["box"]
        page = page.copy()
        page[y:b, x:r] = original[y:b, x:r]
    second = sample(page, seq)
    if fault == "bad_stamp":
        second.ms = first.ms
    p.update(second, view, axes)
    now = state(second, reset="gap" if fault == "reset" else None)
    if fault == "late_swap":
        assert p.done == {0}
        page = placed(original, p, 0, (1, 3, 2))
    assert not p.offer(page, now)


@pytest.mark.parametrize("turn", range(4))
def test_single_survivor_rechecked_against_all_prior_icons_during_expansion(turn):
    original = toolbar(range(4))
    page = toolbar((3,))
    enlarged = page.copy()
    enlarged[303:349, 177:223] = cv.resize(page[307:345, 181:219], (46, 46))

    def rotate(image):
        return np.rot90(image, turn).copy()

    original, page, enlarged = map(rotate, (original, page, enlarged))
    boxes = measure(original)["members"]
    j = 0 if turn in (1, 2) else 3
    survivor = slot_reflow.measure(original, boxes, sample(page), measure(page), {j})
    assert survivor
    assert slot_selection._identities(page, enlarged, survivor.boxes, 0, (original, boxes, (j,)))
    assert not slot_selection._identities(page, enlarged, survivor.boxes, 0, (original, boxes, ((j + 1) % 4,)))
