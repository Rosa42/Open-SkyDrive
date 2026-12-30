"""Pure geometry of aligned, partially occluded controls. No input dispatch."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.crossings import CrossingStream
from freefall.perception.repeated_controls import measure

if __package__:
    from .contact_action import Contacts
else:
    from contact_action import Contacts


def layout(*, count=5, letters=True, second=True, hide_center=False):
    im = np.full((230, 486, 3), 48, np.uint8)
    objects = []
    for i in range(count):
        x = 82 + 70 * i
        cv.rectangle(im, (x - 33, 32), (x + 33, 192), (218, 182, 155), -1)
        if letters:
            name = chr(80 + i)
            cv.putText(im, name, (x - 7, 176), cv.FONT_HERSHEY_SIMPLEX, 0.65, (20, 20, 20), 2)
            objects.append(
                dict(
                    text=name,
                    box=[x - 9, 158, x + 10, 181],
                    id=i,
                    status="observed",
                    evidence=dict(text=dict(ms=50, seq=1)),
                )
            )
        if hide_center:
            cv.rectangle(im, (x - 9, 15), (x + 9, 96), (7, 102, 91), -1)
    if second:
        for i in range(count - 1):
            x = 117 + 70 * i
            cv.rectangle(im, (x - 17, 32), (x + 17, 138), (13, 28, 15), -1)
            if letters:
                name = str(i)
                cv.putText(im, name, (x - 6, 87), cv.FONT_HERSHEY_SIMPLEX, 0.56, (230, 220, 199), 2)
                objects.append(
                    dict(
                        text=name,
                        box=[x - 8, 70, x + 10, 92],
                        id=50 + i,
                        status="observed",
                        evidence=dict(text=dict(ms=50, seq=1)),
                    )
                )
    return im, objects


def inside(box, point):
    return box[0] <= point[0] < box[2] and box[1] <= point[1] < box[3]


@pytest.mark.parametrize("transpose,flip", [(False, False), (False, True), (True, False), (True, True)])
def test_current_exposed_surfaces_support_independent_text_crops(transpose, flip):
    image, labels = layout()
    if transpose:
        image = cv.transpose(image)
        for obj in labels:
            x, y, r, b = obj["box"]
            obj["box"] = [y, x, b, r]
    if flip:
        image = 255 - image
    source = image.copy()
    groups = measure(image)
    assert len(groups) == len(labels)
    assert all(o["axis"] == ("y" if transpose else "x") for o in groups)
    assert {o["members"] for o in groups} == {4, 5}
    assert all("text" not in o and "id" not in o for o in groups)
    for obj in labels:
        l, t, r, b = obj["box"]
        center = (l + r) // 2, (t + b) // 2
        matches = [o for o in groups if inside(o["surface"], center)]
        assert len(matches) == 1
        assert len(matches[0]["label_boxes"]) == 1
        assert inside(matches[0]["label_boxes"][0], center)
    assert np.array_equal(image, source)


def test_no_label_assignment_or_fabricated_glyph_on_blank_surfaces():
    image, _ = layout(letters=False)
    rows = measure(image)
    assert rows and not any(o["label_boxes"] for o in rows)
    out = CrossingStream().feed(image, dict(ms=50, epoch=3, seq=1, objects=[]))
    assert not out["targets"] and not out["events"]


def test_no_completion_from_an_isolated_pair_or_a_misaligned_third_region():
    image, _ = layout(count=2)
    assert not measure(image)
    image, _ = layout(count=3, second=False)
    image[:, 190:260] = np.roll(image[:, 190:260], 25, axis=0)
    assert not measure(image)


def test_a_center_occluder_cannot_be_bridged_by_a_bounding_box():
    image, _ = layout(second=False, hide_center=True)
    rows = measure(image)
    assert all(not inside(o["surface"], (82, 174)) for o in rows)


def packet(objects):
    return dict(ms=100, epoch=3, seq=2, objects=objects)


def test_extra_geometry_is_current_and_never_overrides_explicit_candidates():
    image, labels = layout()
    state = packet(labels)
    old = deepcopy(state)
    stream = CrossingStream()
    data = stream.feed(image, state)
    assert state == old and not data["events"]
    assert len([o for o in data["targets"] if o["source"] == "outline"]) == len(labels)
    other = CrossingStream().feed(image, state, controls=[])
    assert all(o["source"] == "text" for o in other["targets"])
    empty = np.full_like(image, 48)
    for obj in labels:
        x, y, r, b = obj["box"]
        empty[y:b, x:r] = image[y:b, x:r]
    after = stream.feed(empty, dict(state, seq=3, ms=120))
    assert not any(o["source"] == "outline" and o["id"] == 2 for o in after["targets"])


@pytest.mark.parametrize("condition", ["unread", "conflict", "old", "invalid"])
def test_no_inferred_label_when_evidence_is_missing_or_ambiguous(condition):
    image, labels = layout()
    if condition == "unread":
        labels[2]["text"] = ""
    if condition == "conflict":
        labels.append(dict(labels[2], id=88, text="Z"))
    if condition == "old":
        labels[2]["evidence"]["text"]["ms"] = -9000
    if condition == "invalid":
        labels[2]["status"] = "ambiguous"
    data = CrossingStream().feed(image, packet(labels))
    assert not any(o["id"] in (2, 88) for o in data["targets"])


def test_observation_summary_contains_only_counts_and_never_fabricates_an_action():
    logs = []
    contacts = Contacts(dict(selection="respond", review=False), lambda **kw: logs.append(kw))
    image = np.zeros((60, 95, 3), np.uint8)
    for i in range(256):
        now = i * 20
        state = dict(seq=i, ms=now, expires_ms=now + 120, epoch=1, objects=[])
        assert contacts.propose(image, state, lambda now=now: now) is None
    assert logs == [dict(event="contact_counts", counts={"reset": 1, "no_targets": 255})]
