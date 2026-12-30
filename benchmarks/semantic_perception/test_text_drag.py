"""Direct text drag receipts using generated screens and OCR packets only."""

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .text_drag import TextDragProof
else:
    from text_drag import TextDragProof


def scene(moved, seq, ms, *, stamp=None, name="Parcel", ink=None, origin=(135, 69), end=(275, 222)):
    x, y = end if moved else origin
    image = np.empty((298, 430, 3), np.uint8)
    image[:] = 24 + np.arange(image.shape[0], dtype=np.uint8)[:, None, None] // 2
    (w, h), _ = cv.getTextSize(name, cv.FONT_HERSHEY_SIMPLEX, 1.3, 3)
    left, top = x - w // 2, y - h // 2
    cv.putText(image, name if ink is None else ink, (left, top + h), 0, 1.3, (232, 230, 195), 3, cv.LINE_AA)
    region = (left - 3, top - 4, left + w + 3, top + h + 5)
    box = [region[0] - 3, region[1] - 2, region[2] + 4, region[3] + 1]
    binding = dict(
        kind="placement", caption=name, id=21 if moved else 9, inspector=None, region=region, box=(18, 13, 405, 276)
    )
    sample, when = stamp or (seq - 1, ms - 70)
    obj = dict(
        id=binding["id"],
        box=box,
        status="observed",
        text=name,
        since=11 if moved else 3,
        evidence=dict(text=dict(seq=sample, ms=when)),
    )
    return image, dict(stream="view", epoch=3, seq=seq, ms=ms, objects=[obj]), binding


def start(**params):
    return TextDragProof(*scene(False, 10, 1000, **params), params.get("end", (275, 222)))


@pytest.mark.parametrize(
    "name,origin,end", [("Parcel", (135, 69), (275, 222)), ("Yx-83", (204, 192), (204, 48))]
)
def test_two_different_post_motion_publications_required_on_gradient(name, origin, end):
    args = dict(name=name, origin=origin, end=end)
    proof = start(**args)
    for seq in (16, 17, 18):
        assert not proof.reacquired(*scene(True, seq, seq * 100, stamp=(14, 1400), **args))
    assert proof.reacquired(*scene(True, 19, 1900, **args))
    assert proof.reacquired(*scene(True, 20, 2000, stamp=(18, 1830), **args))


@pytest.mark.parametrize(
    "fault",
    [
        "old_retained", "old_id", "old_ink", "old_replaced", "busy_landing", "blank", "changed_letter",
        "conflict", "extra", "caption", "case", "track", "projected", "not_born", "old_ocr", "future",
        "no_evidence", "missing", "source", "epoch", "reset", "canvas", "location", "size", "ocr_box", "inspector",
        "kind", "out_of_bounds", "no_pixels", "stale", "displaced", "before_missing", "before_duplicate",
        "before_stale", "before_scope", "before_projected", "before_unread", "before_track", "same_site", "off_canvas",
    ],
)
def test_neither_metadata_nor_pixels_alone_establish_motion(fault):
    image, state, bound = scene(False, 10, 1000)
    old = state["objects"][0]
    if fault == "busy_landing":
        image[160:] = scene(True, 14, 1400)[0][160:]
    if fault == "before_missing":
        state["objects"].clear()
    if fault == "before_duplicate":
        state["objects"].append(dict(old, id=12))
    if fault == "before_stale":
        state.update(ms=2500)
    if fault == "before_scope":
        bound["caption"] += "!"
    if fault == "before_projected":
        old["evidence"].update(moving_text=old["evidence"]["text"])
    if fault == "before_track":
        old["status"] = "tracked"
    if fault == "before_unread":
        image[:] = 31
    destination = {"off_canvas": (405, 222), "same_site": (135, 69)}.get(fault, (275, 222))
    proof = TextDragProof(image, state, bound, destination)
    for seq in (32, 33, 34):
        ink = {"changed_letter": "Parccl", "blank": ""}.get(fault)
        frame, current, new = scene(True, seq, seq * 100, ink=ink)
        now = current["objects"][0]
        if fault == "old_retained":
            current["objects"].append(dict(id=9))
        if fault == "old_id":
            now["id"] = new["id"] = 9
        if fault == "old_ink":
            frame[:125] = image[:125]
        if fault == "old_replaced":
            cv.circle(frame, (135, 69), 5, (250, 100, 15), -1)
        if fault in ("extra", "conflict"):
            current["objects"].append(dict(now, id=23, text="PARCEL" if fault == "extra" else "Other"))
        if fault == "caption":
            new["caption"] = "Other"
        if fault == "case":
            now["text"] = "parcel"
        if fault == "track":
            now["status"] = "tracked"
        if fault == "projected":
            now["evidence"].update(visual={})
        if fault == "not_born":
            now["since"] = 9
        if fault == "old_ocr":
            now["evidence"]["text"].update(seq=10, ms=1000)
        if fault == "future":
            now["evidence"]["text"]["seq"] = seq + 1
        if fault == "stale":
            now["evidence"]["text"].update(seq=seq - 14, ms=seq * 100 - 1400)
        if fault == "no_evidence":
            now.pop("evidence")
        if fault == "missing":
            current["objects"].clear()
        if fault == "source":
            current["stream"] = "another"
        if fault == "epoch":
            current["epoch"] += 1
        if fault == "reset":
            current["reset"] = "gap"
        if fault == "canvas":
            new["box"] = (18, 14, 405, 276)
        if fault in ("location", "size", "out_of_bounds"):
            l, t, r, b = new["region"]
            new["region"] = dict(
                location=(l, t + 15, r, b + 15), size=(l - 30, t, r + 30, b), out_of_bounds=(l, t, 490, b)
            )[fault]
            now["box"] = list(new["region"])
        if fault == "ocr_box":
            now["box"] = list(bound["region"])
        if fault == "inspector":
            new["inspector"] = "other"
        if fault == "kind":
            new["kind"] = "selection"
        if fault == "no_pixels":
            frame = None
        if fault == "displaced":
            frame = np.roll(frame, 14, axis=1)
        assert not proof.reacquired(frame, current, new)


@pytest.mark.parametrize("side", ["origin", "landing"])
@pytest.mark.parametrize("conflict", ["flat_obstruction", "text_observation"])
def test_empty_sites_need_clear_pixels_and_no_contradictory_reading(side, conflict):
    image, state, binding = scene(False, 10, 1000)
    proof = start()
    for seq in (16, 17):
        frame, current, new = scene(True, seq, 100 * seq)
        site = new["region"] if side == "landing" else binding["region"]
        scene_image, packet = (image, state) if side == "landing" else (frame, current)
        l, t, r, b = site
        if conflict == "flat_obstruction":
            scene_image[t:b, l:r] = 209
        else:
            packet["objects"].append(dict(id=17, text="Elsewhere", box=list(site)))
        if side == "landing" and seq == 16:
            proof = TextDragProof(image, state, binding, (275, 222))
        assert not proof.reacquired(frame, current, new)


@pytest.mark.parametrize(
    "fault", ["late_first", "late_second", "late_stamp", "reused_seq", "reused_ms", "other_birth", "other_id", "drift"]
)
def test_old_receipts_or_two_different_tracks_cannot_be_pooled(fault):
    proof = start()
    first = 4220 if fault == "late_first" else 4000
    second = 4300 if fault in ("late_first", "late_second") else 4150
    assert not proof.reacquired(*scene(True, 40, first))
    image, state, binding = scene(True, 41, second)
    obj = state["objects"][0]
    if fault == "late_stamp":
        obj["evidence"]["text"]["ms"] = second + 1
    if fault == "reused_seq":
        obj["evidence"]["text"]["seq"] = 39
    if fault == "reused_ms":
        obj["evidence"]["text"]["ms"] = first - 70
    if fault == "other_birth":
        obj["since"] += 1
    if fault == "other_id":
        obj["id"] = binding["id"] = 42
    if fault == "drift":
        image[149, 100] += 5
    assert not proof.reacquired(image, state, binding)


@pytest.mark.parametrize("fault", ["still", "jump", "gap", "late", "drift", "missing", "later_reset"])
def test_only_bounded_consecutive_stationary_rechecks_after_authorization(fault):
    proof = start()
    assert not proof.reacquired(*scene(True, 39, 3950))
    assert proof.reacquired(*scene(True, 40, 4050))
    assert proof.reacquired(*scene(True, 41, 4240))
    image, state, binding = scene(True, 42, 4440)
    if fault == "jump":
        state["seq"] += 1
    if fault == "gap":
        state["ms"] += 140
    if fault == "late":
        state["ms"] = 7301
    if fault == "drift":
        image[69, 293] += 4
    if fault == "missing":
        state["objects"].clear()
    if fault == "later_reset":
        state["reset"] = "resize"
    assert proof.reacquired(image, state, binding) is (fault == "still")
    assert proof.reacquired(*scene(True, 43, 4610)) is (fault == "still")
