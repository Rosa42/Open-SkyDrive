import numpy as np
import cv2 as cv
import pytest

if __package__:
    from .drag_result import DragProof
else:
    from drag_result import DragProof


def token(x, y):
    frame = np.full((210, 360, 3), 44, np.uint8)
    cv.circle(frame, (x, y), 25, (202, 141, 43), -1)
    cv.line(frame, (x - 13, y - 4), (x + 7, y + 12), (32, 30, 200), 5)
    return frame


def binding(i, x, y):
    return dict(
        kind="placement", id=i, box=(3, 4, 340, 204), region=(x - 25, y - 25, x + 25, y + 25), inspector="triangle 3/5"
    )


def state(i, seq, ms):
    return dict(epoch=1, stream="s", ms=ms, seq=seq, objects=[dict(id=i, since=seq - 2, status="tracked")])


@pytest.mark.parametrize(
    "variant", ["ok", "duplicate", "retained", "late", "not_new", "old_track", "no_panel", "other", "missed", "reset"]
)
def test_rebind_after_authorized_translation_only(variant):
    before = token(90, 77)
    old = binding(9, 90, 77)
    proof = DragProof(before, state(9, 12, 700), old, [253, 138])
    image = token(254, 138)
    new = binding(10, 254, 138)
    current = state(10, 17, 1120)
    if variant == "duplicate":
        image[:, :130] = before[:, :130]
    if variant == "retained":
        current["objects"].append(dict(id=9))
    if variant == "late":
        current["ms"] = 9900
    if variant == "not_new":
        current["objects"][0]["since"] = 10
    if variant == "old_track":
        current["objects"][0]["status"] = "reappeared"
    if variant == "no_panel":
        new["inspector"] = None
    if variant == "other":
        image[110:163, 225:281] = 233
    if variant == "missed":
        new = binding(10, 237, 148)
    if variant == "reset":
        current["epoch"] = 2
    assert bool(proof.reacquired(image, current, new)) == (variant == "ok")


@pytest.mark.parametrize("fault", ["none", "old_edge", "old_body", "already_there", "recolored", "missing_rim"])
def test_solid_object_requires_vacated_origin_and_new_matching_boundary(fault):
    def dot(x, y):
        result = np.full((210, 360, 3), 122, np.uint8)
        cv.circle(result, (x, y), 25, (169, 163, 125), -1, cv.LINE_AA)
        return result

    before, after = dot(90, 77), dot(253, 138)
    if fault == "old_edge":
        cv.circle(after, (90, 77), 25, (179, 178, 177), 2)
    if fault == "old_body":
        after[52:102, 65:115] = (169, 163, 125)
    if fault == "already_there":
        before[:, 180:] = after[:, 180:]
    if fault == "recolored":
        cv.circle(after, (253, 138), 19, (46, 74, 90), -1)
    if fault == "missing_rim":
        after[113:163, 228:278] = (145, 146, 122)
    proof = DragProof(before, state(9, 12, 700), binding(9, 90, 77), [253, 138])
    result = proof.reacquired(after, state(10, 17, 1120), binding(10, 253, 138))
    assert bool(result) == (fault == "none")


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "jitter",
        "drift",
        "only_once",
        "different",
        "pixels",
        "missing",
        "gap",
        "stale",
        "replaced",
        "late_first",
    ],
)
def test_verified_placement_can_be_rechecked_while_waiting_for_a_fresh_request(fault):
    old, new = binding(9, 90, 77), binding(10, 253, 138)
    proof = DragProof(token(90, 77), state(9, 12, 700), old, [253, 138])
    after = token(253, 138)
    verdict = False
    for index in range(6 if fault != "stale" else 23):
        seq = 34 + index + int(fault == "gap" and index >= 2)
        current = state(10, seq, 3560 + index * 180 + 360 * (fault == "late_first"))
        current["objects"][0]["since"] = 15
        image = after.copy()
        if fault == "jitter":
            image[57, 163] += 2 * (index % 2)
        if fault == "drift":
            image[57, 163] += index
        if index == 2:
            if fault == "pixels":
                image[21:30, 42:58] = 216
            if fault == "replaced":
                current["objects"][0]["since"] = 27
            if fault == "missing":
                current["objects"].clear()
        if fault == "different" and index >= 2:
            new["inspector"] = "triangle 4/5"
        if index == 1 and fault == "only_once":
            continue
        verdict = proof.reacquired(image, current, new)
    assert bool(verdict) == (fault in ("none", "jitter"))
