"""Only observed, contiguous and uncontested silhouettes may resolve moving peers."""

import numpy as np
import pytest

from freefall.perception.constellation import Constellation, _boxes
from freefall.perception.side_motion import SideMotion


def _view(points, vertical=False):
    pic = np.full((400, 620, 3), 45, np.uint8)
    objects = []
    for i, (x, y) in enumerate(points):
        pic[y - 24 : y + 24, x - 26 : x + 26] = (182, 117, 200)
        if not i:
            for dy in (-14, -4, 6):
                pic[y + dy : y + dy + 3, x - 22 : x + 22] = (212, 206, 101)
        box = [x - 26, y - 24, x + 26, y + 24]
        objects.append(dict(box=[box[j] for j in (1, 0, 3, 2)] if vertical else box))
    return (pic.transpose(1, 0, 2).copy() if vertical else pic), objects


def _initial(points, vertical=False, *, observed=None):
    pic, objects = observed if observed else _view(points, vertical)
    tracker = Constellation()
    tracker._add(pic, _boxes(pic, objects), 0)
    tracker._sides = SideMotion.measure(tracker._members, pic)
    tracker._relation = dict(id=tracker._members[0].id, seq=0, ms=0, kind="revealed")
    tracker._certainty = 1
    tracker._seq = tracker._epoch = tracker._ms = 0
    tracker._shape = pic.shape
    return tracker


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize(
    "fault", [None, "drift", "competitor", "stale", "missing", "new_change", "third", "altered", "one_baseline"]
)
def test_two_interiors_must_agree_on_only_the_departing_pair(vertical, fault):
    # A textured bystander settles normally as a different peer begins to move.
    # All detections in the intermediate frame must be genuine and complete.
    points = [(94 + 80 * j, 190) for j in range(6)]
    tracker = _initial([(94, 187), *points[1:]], vertical)
    original = tracker._sides
    prior = [*points[:-1], (494, 193)]
    if fault == "drift":
        prior[0] = (97, 190)
    if fault == "competitor":
        prior.append((310, 305))
    pic, objects = _view(prior, vertical)
    if fault == "altered":
        frame = pic.transpose(1, 0, 2) if vertical else pic
        frame[172:208, 75:114, 0] -= 59
    if fault == "missing":
        objects.pop()
    tracker.update(pic, 90, 0, 1, objects)
    if fault == "stale":
        pic, objects = _view([*prior, (310, 305)], vertical)
        tracker.update(pic, 120, 0, 2, objects)
    moved = points.copy()
    moved[1], moved[5] = (215, 180), (453, 200)
    pic, objects = _view(moved, vertical)
    frame = pic.transpose(1, 0, 2) if vertical else pic
    if fault == "third":
        frame[166:214, 308:360] = 45
    if fault == "new_change":
        frame[173:207, 316:336] = 45
    if fault == "one_baseline":
        frame[166:214, 468:520] = (182, 117, 200)
    ends = original._ends(pic)
    assert ends and not original._departures(pic, ends)
    result = tracker.update(pic, 180, 0, 3 if fault == "stale" else 2, objects)
    if fault:
        assert not original.ids
    else:
        assert original.ids == (2, 6)
        assert result["reason"] == "overlap" and not result["target"] and not result["box"]


def _shallow(points, upper, lower, vertical, fault):
    shown = list(points)
    for j, dy in ((upper, -3), (lower, 3)):
        x, y = shown[j]
        shown[j] = (x, y + dy)
    pic, objects = _view(shown, vertical)
    frame = pic.transpose(1, 0, 2) if vertical else pic
    # The detected outline projects three pixels. Its last row blends
    # into the background. The translated inner border remains visible.
    for j, step in ((upper, -1), (lower, 1)):
        x, y = points[j]
        edge = y + (23 if step > 0 else -24)
        frame[edge + step * 3, x - 26 : x + 26] = 45
        if not (fault == "flat" and j == upper):
            for depth in range(3):
                frame[edge - step * depth, x - 26 : x + 26] = (219, 168, 111)
    if fault == "interior_only":
        x, y = points[upper]
        frame[y - 27 : y - 24, x - 26 : x + 26] = 45
    if fault == "noise":
        x, y = points[upper]
        frame[y - 26 : y - 24, x + 2 : x + 26] = 45
    if fault == "strong_outer":
        x, y = points[upper]
        frame[y - 27, x - 26 : x + 26] = (182, 117, 200)
    if fault == "changed":
        x, y = points[-1]
        frame[y - 24 : y + 24, x - 26 : x + 26] -= 40
    if fault == "short":
        objects[upper]["box"][int(not vertical)] += 1
    if fault == "missing":
        objects.pop()
    if fault == "extra":
        objects.append(dict(box=[195, 290, 247, 338]))
    return pic, objects


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize(
    "fault", [None, "flat", "interior_only", "noise", "short", "missing", "extra", "strong_outer", "changed"]
)
def test_full_contours_and_both_inner_and_outer_borders_are_required(vertical, fault):
    points = [(100 + 80 * j, 215) for j in range(5)]
    tracker = _initial(points, vertical)
    sides = tracker._sides
    pic, objects = _shallow(points, 1, 3, vertical, fault)
    assert sides._ends(pic) is None
    tracker.update(pic, 80, 0, 1, objects)
    if fault:
        assert sides.ids is None and not sides.samples
    else:
        assert sides.ids == (2, 4) and sides.samples == 1
        assert not sides.near and not sides.crossed


@pytest.mark.parametrize("fault", [None, "reverse", "other", "late", "gap", "partial", "noise", "flat"])
def test_directly_separated_outlines_can_only_confirm_the_same_fresh_pair(fault):
    points = [(100 + 80 * j, 215) for j in range(5)]
    tracker = _initial(points)
    tracker._relation["id"] = 2
    sides = tracker._sides
    for q, (distance, shift) in enumerate([(8, 6), (54, 7)], 1):
        moved = points.copy()
        moved[1], moved[2] = (180 + distance, 215 - shift), (260 - distance, 215 + shift)
        pic, objects = _view(moved)
        if q == 2:
            objects[1:3] = [dict(box=[180, 184, 260, 246])]
        result = tracker.update(pic, 80 * q, 0, q, objects)
    assert sides.samples == 2 and sides.near and not sides.crossed
    assert result["reason"] == "overlap" and not result["target"]
    upper, lower = (1, 2) if fault == "reverse" else (2, 3 if fault == "other" else 1)
    pic, objects = _shallow(points, upper, lower, False, fault)
    if fault == "partial":
        objects.pop()
    assert not sides._ends(pic)
    result = tracker.update(pic, 350 if fault == "late" else 240, 0, 4 if fault == "gap" else 3, objects)
    if fault:
        assert not result["box"] and not result["target"] and not sides.crossed
    else:
        assert sides.samples == 3 and sides.crossed
        assert result["target"] == 2 and result["box"] == objects[2]["box"]


def _striped(points, vertical, fault, first=False):
    pic, objects = _view(points, vertical)
    frame = pic.transpose(1, 0, 2) if vertical else pic
    for j, (x, y) in enumerate(points):
        if fault != "flat" or j != 1:
            for dy in range(-18, 18, 6):
                frame[y + dy : y + dy + 3, x - 23 : x + 23] = (88, 213, 100)
        frame[y - 24 : y - 21, x - 26 : x + 26] = (87, 161, 182)
        frame[y + 21 : y + 24, x - 26 : x + 26] = (87, 161, 182)
    if not first:
        x, y = points[1]
        # Only two rows of the negative fringe have solid contrast.
        frame[y - 24, x - 26 : x + 26] = 45
        if fault == "missing_edge":
            frame[y - 23, x - 26 : x + 26] = 45
        if fault == "unrelated":
            frame[y - 23 : y - 21, x + 73 : x + 90] = 221
        if fault == "unregistered":
            frame[y - 14 : y + 14, x - 21 : x + 21] = (49, 78, 214)
        if fault == "altered":
            frame[y - 14 : y + 14, x + 74 : x + 86] = (39, 77, 212)
        if fault == "missing":
            objects.pop()
        if fault == "extra":
            objects.append(dict(box=[203, 290, 255, 338]))
    return pic, objects


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize(
    "fault", [
        None, "rounded", "beyond", "flat", "missing_edge", "unrelated", "unregistered", "altered",
        "missing", "extra", "third", "gap",
    ]
)
def test_both_textures_must_register_and_explain_the_entire_change(vertical, fault):
    points = [(100 + 80 * j, 215) for j in range(5)]
    pic, objects = _striped(points, vertical, fault, first=True)
    tracker = _initial(points, vertical, observed=(pic, objects))
    sides = tracker._sides
    ids = [m.id for m in tracker._members]
    tracker._relation["id"] = ids[1]
    moved = points.copy()
    moved[1], moved[3] = (180, 212), (340, 218)
    if fault in ("rounded", "beyond"):
        moved[1] = (182 if fault == "rounded" else 183, 212)
    if fault == "third":
        moved[2] = (260, 218)
    pic, objects = _striped(moved, vertical, fault)
    assert not sides._ends(pic)
    tracker.update(pic, 80, 0, 2 if fault == "gap" else 1, objects)
    if fault not in (None, "rounded"):
        assert sides.ids is None and not sides.samples
    else:
        assert sides.ids == (ids[1], ids[3]) and sides.samples == 1
        assert not sides.crossed and not sides.near


@pytest.mark.parametrize("fault", [None, "reverse", "unrelated_pair", "stale", "changed", "ambiguous"])
def test_registered_ending_preserves_direction_and_cannot_supply_a_different_pair(fault):
    points = [(100 + 80 * j, 215) for j in range(5)]
    tracker = _initial(points, observed=_striped(points, False, None, first=True))
    tracker._relation["id"] = 2
    sides = tracker._sides
    for q, distance in enumerate([8, 54], 1):
        moved = points.copy()
        moved[1], moved[2] = (180 + distance, 209), (260 - distance, 221)
        pic, objects = _striped(moved, False, None, first=True)
        if q == 2:
            objects[1:3] = [dict(box=[180, 184, 260, 246])]
        result = tracker.update(pic, 80 * q, 0, q, objects)
    assert sides.near and not sides.crossed and result["reason"] == "overlap"

    upper, lower = (1, 2) if fault == "reverse" else (2, 3 if fault == "unrelated_pair" else 1)
    moved = points.copy()
    moved[upper], moved[lower] = (points[upper][0], 212), (points[lower][0], 218)
    pic, objects = _striped(moved, False, None, first=True)
    x, y = moved[upper]
    pic[y - 24, x - 26 : x + 26] = 45
    if fault == "changed":
        pic[y - 18 : y + 18, x - 19 : x + 19] = 210
    if fault == "ambiguous":
        objects.append(dict(box=[204, 295, 256, 343]))
    assert not sides._ends(pic)
    result = tracker.update(pic, 350 if fault == "stale" else 240, 0, 3, objects)
    if fault:
        assert not sides.crossed and not result["target"]
    else:
        assert sides.samples == 3 and sides.crossed
        assert result["box"] == objects[2]["box"] and result["target"] == 2
