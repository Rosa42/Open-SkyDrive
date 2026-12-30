"""Synthetic, single-observation checks for independently measured callout subjects."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import slot_subject as subject
    from .test_slot_subject import scene
else:
    import slot_subject as subject
    from test_slot_subject import scene


def framed(turn=0, *, fault=None, clock=False, invert=False):
    image, clause, _ = scene(missing=True, fault="gone")
    center = 255, 331
    radii = 39, 55
    if clock:
        image[180:243, 178:333] = image[176, 215]
        image[190:231, 181:222] = (89, 149, 201)
        cv.putText(image, "07:36", (236, 220), 0, 0.78, (40, 30, 24), 2)
        tag = (181, 190, 222, 231)
        clause["fragments"] = [
            dict(kind="tag", box=tag, group=0, group_box=(179, 188, 224, 235), text="", confidence=0.95),
            dict(
                kind="number",
                box=(232, 193, 322, 229),
                group=1,
                group_box=(229, 188, 325, 235),
                text="07:36",
                confidence=0.97,
            ),
        ]
    # A compact, non-circular control with separate internal texture.
    cv.ellipse(image, center, radii, 0, 0, 360, (175, 150, 111), -1, cv.LINE_AA)
    if fault != "flat":
        cv.line(image, (234, 327), (271, 349), (45, 59, 232), 6)
        cv.rectangle(image, (244, 304), (273, 316), (36, 198, 165), -1)
    if fault == "open":
        image[310:400, 255:310] = image[400, 380]
    if fault == "nested":
        cv.ellipse(image, center, (32, 48), 0, 0, 360, (8, 17, 26), 2)
    if fault == "duplicate":
        image[273:389, 301:385] = image[273:389, 213:297]
    if fault == "shifted":
        image[273:, :, 0] = np.roll(image[273:, :, 0], 9, axis=1)
    if fault == "outside":
        image[273:] = np.roll(image[273:], 73, axis=1)
    if fault == "occluded":
        image[300:365, 181:306] = image[400, 380]
    if fault == "missing":
        image[273:] = image[400, 380]
    if fault == "pointer":
        image[255:273] = image[400, 380]

    def rotate(b):
        for _ in range(turn):
            l, t, r, d = b
            b = t, image.shape[1] - r, d, image.shape[1] - l
        return b

    if invert:
        image = 255 - image
    for key in ("box", "pointer"):
        clause[key] = rotate(clause[key])
    for fragment in clause["fragments"]:
        fragment["box"] = rotate(fragment["box"])
        if "group_box" in fragment:
            fragment["group_box"] = rotate(fragment["group_box"])
    return np.rot90(image, turn).copy(), clause, rotate((216, 276, 294, 386))


@pytest.mark.parametrize("turn", range(4))
@pytest.mark.parametrize("invert", [True, False])
def test_direct_compact_boundary_needs_independent_evidence(turn, invert):
    page, clause, expected = framed(turn, invert=invert)
    initial, raw = page.copy(), deepcopy(clause)
    found = subject.discover(page, clause)
    assert found and subject._iou(found.box, expected) > 0.90
    assert clause == raw and np.array_equal(page, initial)


def test_separately_verified_content_survives_subject_detection():
    page, clause, expected = framed(clock=True)
    found = subject.discover(page, clause)
    assert found and subject._iou(found.box, expected) > 0.90


@pytest.mark.parametrize(
    "fault", ["flat", "open", "nested", "duplicate", "shifted", "outside", "occluded", "missing", "pointer"]
)
def test_broken_or_competing_contours_are_not_subjects(fault):
    page, clause, _ = framed(fault=fault)
    assert subject.discover(page, clause) is None


@pytest.mark.parametrize(
    "fault",
    [
        "incomplete",
        "unread",
        "crossed",
        "ambiguous",
        "extra",
        "merged",
        "invalid_clock",
        "negated",
        "low_quality",
        "intersect",
    ],
)
def test_additional_fragment_cannot_disappear_or_change_meaning(fault):
    page, clause, _ = framed(clock=True)
    extra = clause["fragments"][-1]
    if fault == "incomplete":
        clause["missing"].append("ocr")
    if fault == "unread":
        extra.update(kind="unread", text="")
    if fault == "crossed":
        extra["stroke"] = dict(line=(237, 215, 315, 202))
    if fault == "ambiguous":
        clause["ambiguous"] = True
    if fault == "extra":
        clause["fragments"].append(dict(extra))
    if fault == "merged":
        extra["group"] = clause["fragments"][0]["group"]
    if fault == "invalid_clock":
        extra["text"] = "27:31"
    if fault == "low_quality":
        extra["confidence"] = 0.4
    if fault == "intersect":
        extra["group_box"] = (205, 188, 325, 235)
    if fault == "negated":
        extra["text"] = "not 07:36"
    assert subject.discover(page, clause) is None
