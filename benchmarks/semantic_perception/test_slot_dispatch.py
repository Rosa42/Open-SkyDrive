from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .slot_dispatch import Placement
    from .test_slot_grid import form
else:
    from slot_dispatch import Placement
    from test_slot_grid import form

from freefall.perception.slot_grid import measure


def sample(img, seq=1):
    return SimpleNamespace(image=img, stream="view", epoch=2, seq=seq, ms=seq * 100)


def state(frame, age=60, **extra):
    return dict(stream="view", epoch=2, seq=frame.seq + 1, ms=frame.ms + age, **extra)


def make():
    image = form(3, 5)
    frame = sample(image)
    grid = measure(image)
    axes = dict(
        status="observed",
        times=["04:00", "07:00", "10:00"],
        time_axis="row",
        tag_axis="col",
        tag_boxes=grid["headers"]["col"],
        time_boxes=grid["headers"]["row"],
    )
    solution = {0: (1, 2), 1: (0, 1), 2: (2, 1), 3: (2, 2)}
    p = Placement(frame, grid, axes, solution, 7)
    return p, frame, grid, axes


def test_one_selection_requires_current_evidence_and_two_readbacks():
    p, frame, grid, axes = make()
    proposal = p.offer(frame.image, state(frame))
    assert proposal["role"] == "select" and proposal["member"] == 0
    # Waiting for model approval must not count as a successful click.
    assert p.offer(frame.image, state(frame))["scope"] == proposal["scope"]
    p.receipt(proposal, state(frame))
    assert not p.offer(frame.image, state(frame))
    p.update(sample(frame.image, 3), grid, axes)
    assert not p.offer(frame.image, state(sample(frame.image, 3)))
    selected = frame.image.copy()
    x, y, r, b = grid["members"][0]
    cv.circle(selected, ((x + r) // 2, (y + b) // 2), (r - x) // 2 + 2, (32, 18, 155), 4)
    p.update(sample(selected, 4), grid, axes)
    target = p.offer(selected, state(sample(selected, 4)))
    assert target["role"] == "assign" and target["cell"] == (1, 2)
    assert not p.offer(frame.image, state(sample(selected, 4)))
    p.receipt(target, state(sample(selected, 4)))
    p.update(sample(selected, 6), grid, axes)
    assert not p.offer(selected, state(sample(selected, 6)))
    placed = frame.image.copy()
    l, t, u, v = target["box"]
    a, d = (l + u - r + x) // 2, (t + v - b + y) // 2
    placed[d : d + b - y, a : a + r - x] = frame.image[y:b, x:r]
    p.update(sample(placed, 7), measure(placed), axes)
    nxt = p.offer(placed, state(sample(placed, 7)))
    assert nxt and nxt["member"] == 1 and nxt["role"] == "select"


@pytest.mark.parametrize(
    "reason", ["reset", "epoch", "expired", "shift", "header", "occupied", "distractor", "unchanged"]
)
def test_wait_on_any_unverified_step(reason):
    p, frame, grid, axes = make()
    image = frame.image.copy()
    current = state(frame)
    if reason == "epoch":
        current["epoch"] += 1
    if reason == "expired":
        current["ms"] += 5000
    if reason == "reset":
        current["reset"] = "gap"
    if reason == "shift":
        image = np.roll(image, 25, axis=1)
    if reason in ("header", "occupied"):
        box = axes["time_boxes"][1] if reason == "header" else p.offer(image, current)["destination"]
        x, y, r, b = box
        image[y:b, x:r] = 0
    if reason in ("distractor", "unchanged"):
        p.receipt(p.offer(image, current), current)
        if reason == "distractor":
            l, t, u, v = grid["members"][2]
            image[t:v, l:u] = 0
        p.update(sample(image, 4), grid, axes)
        current = state(sample(image, 4))
    assert not p.offer(image, current)


@pytest.mark.parametrize("problem", ["none", "other_member", "other_cell", "moved", "partial_confirm"])
def test_fixed_subset_requires_all_identities_and_never_submits(problem):
    from copy import deepcopy

    full, frame, grid, axes = make()
    solution = {0: full.solution[0]}
    assert Placement(frame, grid, axes, solution, 7).reason
    partial = Placement(frame, grid, axes, solution, 7, partial=True)
    assert not partial.reason
    pick = partial.offer(frame.image, state(frame))
    assert pick and pick["partial"] and pick["role"] == "select"
    if problem == "partial_confirm":
        partial.stage, partial.confirm = "confirm", grid["members"][1]
        assert not partial.offer(frame.image, state(frame))
        with pytest.raises(ValueError):
            partial.receipt(dict(pick, role="confirm"), state(frame))
        return
    partial.receipt(pick, state(frame))
    selected = frame.image.copy()
    x, y, r, b = grid["members"][0]
    cv.circle(selected, ((x + r) // 2, (y + b) // 2), (r - x) // 2 + 2, (32, 18, 155), 4)
    revised = deepcopy(grid)
    if problem == "other_cell":
        revised["cells"][-1]["occupancy"] = "occupied"
    if problem == "moved":
        revised["members"].reverse()
    partial.update(sample(selected, 3), revised, axes)
    assign = partial.offer(selected, state(sample(selected, 3)))
    if problem in {"other_cell", "moved"}:
        assert not assign
        return
    assert assign and assign["member"] == 0 and assign["role"] == "assign"
    partial.receipt(assign, state(sample(selected, 3)))
    placed = frame.image.copy()
    l, t, u, v = assign["box"]
    x, y, r, b = grid["members"][0 if problem == "none" else 1]
    a, d = (l + u - r + x) // 2, (t + v - b + y) // 2
    placed[d : d + b - y, a : a + r - x] = frame.image[y:b, x:r]
    partial.update(sample(placed, 6), measure(placed), axes, confirm=grid["members"][1])
    assert partial.done == ({0} if problem == "none" else set())
    assert not partial.submitted and partial.confirm is None
    assert not partial.offer(placed, state(sample(placed, 6)))


@pytest.mark.parametrize("keys", [(), (9,), (-1,), (True,), (0, 0), (0, 1, 2, 3)])
def test_partial_mapping_cannot_replace_an_unverified_full_plan(keys):
    full, frame, grid, axes = make()
    if keys == (0, 0):
        solution = {0: (1, 2), 1: (1, 2)}
    else:
        solution = {i: full.solution[k] for k, i in enumerate(keys)}
    assert Placement(frame, grid, axes, solution, 7, partial=True).reason == "invalid_solution"


def test_unobserved_remote_occupancy_between_readings_vetoes_a_partial_offer():
    full, frame, grid, axes = make()
    partial = Placement(frame, grid, axes, {0: full.solution[0]}, 7, partial=True)
    changed = frame.image.copy()
    x, y, r, b = grid["cells"][-1]["box"]
    changed[y:b, x:r] = 0
    assert not partial.offer(changed, state(frame))


def _expanding_group(fault=None, turns=0):
    page = form(4, 6, toolbar=False)
    page = np.pad(page, ((0, 120), (0, 0), (0, 0)), constant_values=244)
    inks = [(162, 60, 36), (42, 144, 203), (54, 68, 190), (188, 169, 70)]
    centers = [(142 + j * 84, 418) for j in range(len(inks))]
    for j, ((x, y), ink) in enumerate(zip(centers, inks)):
        cv.circle(page, (x, y), 33, ink, -1, cv.LINE_AA)
        cv.putText(
            page, str((j + 3) % 6), (x - 15, y + 11), cv.FONT_HERSHEY_SIMPLEX, 1.2, (232, 240, 254), 3, cv.LINE_AA
        )
    if fault == "twin":
        page[383:453, 191:261] = page[383:453, 107:177]
    after = page.copy()
    x, y = centers[0]
    a, b = centers[int(fault == "wrong")]
    patch = cv.resize(page[b - 34 : b + 34, a - 34 : a + 34], (80, 80))
    if fault == "moved":
        x += 8
    after[y - 40 : y + 40, x - 40 : x + 40] = patch
    if fault != "no_outline":
        cv.rectangle(after, (x - 40, y - 40), (x + 39, y + 39), (9, 8, 2), 3)
    if fault == "other":
        cv.circle(after, centers[2], 34, (12, 12, 12), 5)
    if fault == "absent":
        after[380:456, 270:350] = 244
    if fault == "intruder":
        after[380:456, 432:512] = page[380:456, 270:350]
    before = sample(np.rot90(page, turns).copy())
    selected = np.rot90(after, turns).copy()
    grid = measure(before.image)
    axes = dict(
        status="observed",
        times=["01:00", "03:00", "05:00", "07:00"],
        time_axis="row" if not turns else "col",
        tag_axis="col" if not turns else "row",
        tag_boxes=grid["headers"]["col" if not turns else "row"],
        time_boxes=grid["headers"]["row" if not turns else "col"],
    )
    solution = {i: (0, i) for i in range(len(centers))}
    p = Placement(before, grid, axes, solution, 7)
    p.receipt(p.offer(before.image, state(before)), state(before))
    # The generic grouping can fail after scaling changes the relative
    # spacing. Require fresh evidence for every symbol independently.
    visible = dict(measure(selected), member_status="unknown", members=[])
    return p, before, selected, visible, axes


@pytest.mark.parametrize("turns", [0, 3])
def test_expansion_needs_a_complete_group_and_two_stable_observations(turns):
    p, before, selected, grid, axes = _expanding_group(turns=turns)
    p.update(sample(selected, 3), grid, axes)
    assert not p.offer(selected, state(sample(selected, 3)))
    p.update(sample(selected, 4), grid, axes)
    current = state(sample(selected, 4))
    offer = p.offer(selected, current)
    assert offer and offer["role"] == "assign" and offer["member"] == 0 and offer["cell"] == (0, 0)
    assert not p.offer(before.image, current)
    moved = selected.copy()
    l, t, u, v = p.grid["members"][-1]
    moved[t:v, l:u] = 10
    assert not p.offer(moved, current)
    unexpected = selected.copy()
    l, t, u, v = p.grid["cells"][-1]["box"]
    unexpected[t:v, l:u] = 10
    assert not p.offer(unexpected, current)
    if not turns:
        extra = selected.copy()
        extra[380:456, 432:512] = before.image[380:456, 270:350]
        assert not p.offer(extra, current)


@pytest.mark.parametrize(
    "fault",
    ["wrong", "moved", "no_outline", "other", "absent", "intruder", "twin", "ambiguous", "late", "epoch", "flash"],
)
def test_expansion_cannot_resolve_an_ambiguous_or_stale_selection(fault):
    p, before, selected, grid, axes = _expanding_group(fault)
    if fault == "ambiguous":
        grid["member_status"] = "ambiguous"
    p.update(sample(selected, 3), grid, axes)
    current = sample(selected, 39 if fault == "late" else 4)
    if fault == "epoch":
        current.epoch += 1
    if fault == "flash":
        current.image = before.image
    p.update(current, grid, axes)
    assert p.stage == "select" and not p.offer(current.image, state(current))


def test_partial_selection_still_needs_a_complete_measured_member_list():
    full, before, selected, grid, axes = _expanding_group()
    p = Placement(before, full.grid, axes, {0: (0, 0)}, 7, partial=True)
    p.receipt(p.offer(before.image, state(before)), state(before))
    for q in (3, 4):
        p.update(sample(selected, q), grid, axes)
    assert p.reason == "changed_members" and not p.offer(selected, state(sample(selected, 4)))


def test_an_unrelated_cell_changing_blocks_expanded_selection():
    p, _, selected, grid, axes = _expanding_group()
    grid["cells"][-1]["occupancy"] = "occupied"
    for q in (3, 4):
        p.update(sample(selected, q), grid, axes)
    assert p.stage == "select" and not p.offer(selected, state(sample(selected, 4)))


@pytest.mark.parametrize("fault", ["none", "flash", "old", "stale", "other", "moved", "expired"])
def test_continuing_outline_requires_fresh_whole_group_evidence(fault):
    p, before, selected, grid, axes = _expanding_group()
    for q in (3, 4):
        p.update(sample(selected, q), grid, axes)
    assert p.offer(selected, state(sample(selected, 4)))
    if fault == "stale":
        assert not p.offer(selected, state(sample(selected, 19)))
        return
    if fault == "old":
        p.update(sample(selected, 19), grid, axes)
        assert not p.offer(selected, state(sample(selected, 19)))
        return
    for q in (9, 14, 19, 24, 29, 34):
        current = selected
        if q == 9:
            if fault == "flash":
                current = before.image
            if fault in ("other", "moved"):
                current = _expanding_group(fault)[2]
        p.update(sample(current, q), grid, axes)
    if fault == "expired":
        p.update(sample(selected, 40), grid, axes)
        assert not p.offer(selected, state(sample(selected, 40)))
    else:
        offer = p.offer(selected, state(sample(selected, 34)))
        assert bool(offer) is (fault == "none")
        if offer:
            assert offer["role"] == "assign" and offer["member"] == 0
