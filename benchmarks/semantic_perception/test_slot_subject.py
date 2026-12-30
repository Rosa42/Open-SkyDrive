"""Synthetic pointer and icon observations, with no game or model input."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception import visual_clauses as vc

if __package__:
    from . import slot_actions as actions, slot_subject as subject
    from .slot_subject import capture, recover
else:
    import slot_actions as actions
    import slot_subject as subject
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


def weak_scene(turn=0, flip=False, fault=None):
    image, clause, box = scene(0, missing=True, fault="gone")
    x, y, r, b = box
    cx, cy = (x + r) // 2, (y + b) // 2
    fill = (39, 35, 26)
    cv.circle(image, (cx, cy), 38, fill, -1)
    cv.rectangle(image, (cx - 18, cy - 17), (cx + 10, cy - 10), (145, 201, 223), -1)
    cv.line(image, (cx - 19, cy + 15), (cx + 13, cy - 8), (128, 205, 142), 4)
    if fault == "duplicate":
        image[y:b, x + 89 : r + 89] = image[y:b, x:r]

    def transform(rect):
        for _ in range(turn):
            x, y, r, b = rect
            rect = y, image.shape[1] - r, b, image.shape[1] - x
        return rect

    clause["box"] = transform(clause["box"])
    clause["pointer"] = transform(clause["pointer"])
    clause["fragments"][0]["box"] = transform(clause["fragments"][0]["box"])
    if flip:
        image = image[:, :, ::-1]
    return np.ascontiguousarray(np.rot90(image, turn)), clause, transform(box)


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("flip", [False, True])
def test_weak_independent_pair_is_rediscovered_only_in_current_pixels(turn, flip):
    image, clause, box = weak_scene(turn, flip)
    saved = deepcopy(clause)
    before = image.copy()
    found = subject.discover(image, clause)
    assert found and subject._iou(found.box, box) > 0.80
    assert clause == saved and np.array_equal(before, image)


@pytest.mark.parametrize(
    "fault",
    [
        "direct",
        "duplicate",
        "blank",
        "ambiguous",
        "text",
        "crossout",
        "second",
        "no_pointer",
        "no_tag",
        "wrong_side",
        "low",
        "other_missing",
    ],
)
def test_weak_independent_pair_never_bypasses_primary_evidence(fault):
    image, clause, box = weak_scene(fault=fault)
    if fault == "direct":
        image, clause, box = scene(missing=True)
    if fault == "blank":
        l, t, r, b = box
        image[t:b, l:r] = 50
    if fault == "ambiguous":
        clause["ambiguous"] = True
    if fault == "text":
        clause["fragments"][0]["text"] = "only"
    if fault == "crossout":
        clause["fragments"][0]["stroke"] = {"scope": "group"}
    if fault == "second":
        clause["fragments"] *= 2
    if fault == "no_pointer":
        clause["pointer"] = None
    if fault == "no_tag":
        clause["fragments"][0]["kind"] = "unread"
    if fault == "wrong_side":
        clause["pointer"] = (20, 22, 28, 46)
    if fault == "low":
        clause["confidence"] = 0.22
    if fault == "other_missing":
        clause["missing"].append("ocr")
    assert subject.discover(image, clause) is None


@pytest.mark.parametrize("fault", ["missing", "second", "shift", "nested"])
def test_distinct_projections_must_agree_on_the_only_outline(monkeypatch, fault):
    image, clause, box = weak_scene()
    original = subject.symbol_memory.propose_symbols
    calls = []

    def disturbed(crop):
        result = original(crop)
        calls.append(True)
        if len(calls) != 3 or len(result) != 1:
            return result
        x, y, r, b = result[0]
        if fault == "missing":
            return []
        if fault == "second":
            return result + [(x - 14, y, r - 14, b)]
        if fault == "nested":
            return result + [(x + 4, y + 4, r - 4, b - 4)]
        return [(x + 4, y, r + 4, b)]

    monkeypatch.setattr(subject.symbol_memory, "propose_symbols", disturbed)
    assert subject.discover(image, clause) is None
    assert len(calls) >= 3


@pytest.mark.parametrize("fault", [None, "hint", "epoch", "audio", "revision", "issues", "stale"])
def test_current_detection_never_becomes_a_reusable_hint(fault):
    from types import SimpleNamespace

    image, clause, _ = weak_scene()
    reading = dict(clauses=[], issues=[], revision=[], proofs=[], bubble=clause)
    sample = SimpleNamespace(stream="local", epoch=1, seq=11, ms=570, image=image)
    holder = actions.Slots({}, lambda **kw: None)
    key = holder._subject_scope(sample, 3)
    hint = (key, 8, 220, object()) if fault == "hint" else None
    probe = actions._find_subject(sample, reading, key, hint)
    reading["subject_probe"] = holder._scope(sample), key, hint, probe
    if fault == "epoch":
        sample.epoch += 1
    if fault == "stale":
        sample.seq += 1
    if fault == "revision":
        reading["revision"].append({})
    if fault == "issues":
        reading["issues"].append("unresolved_revision")
    out = holder._resolve_subject(sample, reading, 4 if fault == "audio" else 3, hint)
    assert bool(out["clauses"]) is (fault is None)
    assert holder.subject_hint is None
