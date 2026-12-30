"""Synthetic pointer and icon observations, with no game or model input."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception import visual_clauses as vc

if __package__:
    from .slot_subject import capture, recover
else:
    from slot_subject import capture, recover


def scene(turn=0, shift=(0, 0), *, missing=False, palette=0, fault=None):
    image = np.full((510, 510, 3), (25, 31, 26), np.uint8)
    paper = (221, 209, 197)
    pane = (171, 167, 339, 255)
    image[167:255, 171:339] = paper
    fragment = (224, 190, 281, 231)
    image[190:231, 224:281] = (64, 75, 157)
    cv.fillConvexPoly(image, np.array([(240, 254), (270, 254), (255, 271)]), paper)
    cx, cy = 255 + shift[0], 321 + shift[1]
    source = cx - 40, cy - 40, cx + 40, cy + 40
    if fault != "gone":
        cv.circle(image, (cx, cy), 38, (140, 95, 52), -1, cv.LINE_AA)
        cv.circle(image, (cx - 9, cy - 6), 11, (32, 220, 181), -1, cv.LINE_AA)
        cv.line(image, (cx - 18, cy + 12), (cx + 18, cy - 15), (139, 239, 244), 5)
        cv.rectangle(image, (cx + 8, cy + 8), (cx + 19, cy + 19), (231, 33, 123), -1)
    patch = image[cy - 40 : cy + 40, cx - 40 : cx + 40]
    if fault == "flat":
        patch[:] = 57
    if fault == "other":
        patch[:] = cv.flip(patch, 1)
    if fault == "tint":
        patch[:] = cv.add(patch, (66, 70, 65))
    if fault == "blur":
        patch[:] = cv.GaussianBlur(patch, (17, 17), 8)
    if fault == "duplicate":
        image[cy - 40 : cy + 40, cx + 45 : cx + 125] = patch
    if fault == "elsewhere":
        image[345:425, 80:160] = patch
        patch[:] = 48
    if fault == "different_content":
        image[199:212, 246:260] = 217
    if fault == "second_pointer":
        cv.fillConvexPoly(image, np.array([(287, 254), (317, 254), (302, 271)]), paper)
    if palette:
        image = 255 - image

    def rotate(rect):
        for _ in range(turn):
            x, y, r, b = rect
            rect = y, 510 - r, b, 510 - x
        return rect

    image = np.ascontiguousarray(np.rot90(image, turn))
    pane, source, fragment = map(rotate, (pane, source, fragment))
    color, _ = vc._rim(vc._crop(image, pane))
    pointers = list(vc._pointers(image, pane, color))
    assert len(pointers) == (2 if fault == "second_pointer" else 1)
    clause = dict(
        kind="bubble",
        subject=None if missing else source,
        missing=["subject"] if missing else [],
        box=pane,
        pointer=pointers[0][0],
        confidence=0.94,
        ambiguous=False,
        fragments=[dict(kind="tag", box=fragment, text="")],
    )
    return image, clause, source


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("palette", [0, 1])
def test_independent_current_box_follows_the_pointer_on_each_side(turn, palette):
    first, clause, original = scene(turn, palette=palette)
    saved = deepcopy(clause)
    hint = capture(first, clause)
    assert hint is not None and saved == clause
    first[:] = 0
    clause.clear()
    current, new, target = scene(turn, (3, 4), missing=True, palette=palette)
    saved = deepcopy(new)
    pixels = current.copy()
    assert target != original
    assert recover(current, new, hint) == target
    assert saved == new and np.array_equal(current, pixels)
    assert capture(current, new) is None
    assert recover(current, new, None) is None


@pytest.mark.parametrize("fault", ["flat", "duplicate", "second_pointer", "gone"])
def test_hint_requires_a_unique_valid_textured_reference(fault):
    image, clause, _ = scene(fault=fault)
    assert capture(image, clause) is None


@pytest.mark.parametrize("change", ["faint_corner", "fill", "interior", "rim", "other_tag", "new_mark"])
def test_same_site_is_not_enough_for_a_changed_fragment(change):
    image, clause, _ = scene()
    hint = capture(image, clause)
    current, new, target = scene(missing=True)
    tag = new["fragments"][0]
    x, y, r, b = tag["box"]
    if change == "faint_corner":
        current[y : y + 2, x : x + 2] += 3
    if change == "fill":
        current[y:b, x:r] += 1
    if change == "interior":
        current[y + 18, x + 16, 1] += 1
    if change == "rim":
        current[y : y + 2, x:r, 0] += 35
    if change == "other_tag":
        tag["kind"] = "symbol"
    if change == "new_mark":
        tag["stroke"] = dict(line=[x, y, r, b])
    assert recover(current, new, hint) == (target if change == "faint_corner" else None)


@pytest.mark.parametrize(
    "fault",
    [
        "flat", "duplicate", "second_pointer", "gone", "other", "tint", "blur", "elsewhere", "different_content",
        "has_subject", "missing_other", "no_missing", "conflict", "no_fragments", "wrong_pointer", "no_pointer",
        "banner", "invalid_pane", "wrong_side", "clipped", "low_confidence", "wrong_content",
        "off_axis", "too_far", "wrong_view", "erased_pointer", "other_surface", "changed_shading",
    ],
)
def test_missing_is_not_permission_to_guess(fault):
    image, clause, _ = scene()
    hint = capture(image, clause)
    shift = {"off_axis": (38, 0), "too_far": (0, 28)}.get(fault, (0, 0))
    frame, new, target = scene(int(fault == "wrong_side"), shift, missing=True, fault=fault)
    if fault == "has_subject":
        new["subject"] = target
    if fault == "missing_other":
        new["missing"].append("ocr")
    if fault == "no_missing":
        new["missing"] = []
    if fault == "conflict":
        new["ambiguous"] = True
    if fault == "no_fragments":
        new["fragments"] = []
    if fault == "wrong_pointer":
        new["pointer"] = tuple(k + 1 for k in new["pointer"])
    if fault == "no_pointer":
        new["pointer"] = None
    if fault == "erased_pointer":
        frame[255:279] = 0
    if fault == "banner":
        new["kind"] = "banner"
    if fault == "invalid_pane":
        new["box"] = [12, 25, 24, 702]
    if fault == "clipped":
        frame = frame[:305]
    if fault == "low_confidence":
        new["confidence"] = 0.3
    if fault == "wrong_content":
        new["fragments"][0].update(text="Another")
    if fault == "wrong_view":
        frame = frame[:, :-1]
    if fault == "other_surface":
        frame = np.roll(frame, 60, axis=1)
        for item, field in ((new, "box"), (new, "pointer"), (new["fragments"][0], "box")):
            item[field] = tuple(v + 60 if i % 2 == 0 else v for i, v in enumerate(item[field]))
    if fault == "changed_shading":
        frame[167:255, 171:339] = 0
    assert recover(frame, new, hint) is None
