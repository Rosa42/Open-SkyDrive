"""Anonymous synthetic regions. No action or expected destination."""

from types import SimpleNamespace as Obj
import cv2 as cv
import numpy as np
import pytest
from freefall.perception import constellation as c
from freefall.perception.still_guard import Still


def run(fault="", transpose=False, count=5):
    def rect(x, y=65, w=38, h=44):
        box = (x, y, x + w, y + h)
        return (y, x, y + h, x + w) if transpose else box

    sites = [rect(32 + i * 70) for i in range(count)]
    axis = int(transpose)
    u = sites[-2][axis]
    v = sites[-1][axis]

    def draw(boxes):
        im = np.full((185, 80 + 70 * count, 3), 31, np.uint8)
        if transpose:
            im = im.transpose(1, 0, 2).copy()
        for x, y, r, b in boxes:
            cv.rectangle(im, (x, y), (r - 1, b - 1), (231, 222, 152), -1)
            cv.rectangle(im, (x + 6, y + 8), (r - 7, b - 9), (50, 87, 110), -1)
            cv.circle(im, ((x + r) // 2, (y + b) // 2), 5, (126, 172, 202), -1)
        return im

    origin = draw(sites)
    members = [
        c._Member(i, b, b, c._thumb(origin, b), c._rim(origin, b), 100, status="tracked")
        for i, b in enumerate(sites, 1)
    ]
    initial = [*sites]
    if fault == "non_direct":
        initial.pop(0)
    if fault == "untracked":
        members[0].status = "moved"
    if fault == "missing":
        members[-1].misses = 1
    if fault == "nonunique":
        initial.append(rect(33))
    if fault == "empty_patch":
        origin[:] = 0
    guard = Still.capture(members, 1, origin, initial, 100, 250)
    if not guard:
        return None
    sides = Obj(
        starts={m.id: c._center(m.box)[axis] for m in members},
        samples=1,
        axis=axis,
        invalid=False,
        near=False,
        crossed=False,
        ids=(count - 1, count),
        width=38,
        seen_ms=160,
        last=[u + 30, v + 6],
    )
    members[-2].observe(rect(u + 10, 61), 160)
    members[-1].observe(rect(v - 10, 69), 160)
    moving = [m.box for m in members]
    if fault == "target_switched":
        sides.ids = (1, count)
    if fault == "projected":
        members[-1].velocity = (-5, 0) if not transpose else (0, -5)
    if not guard.approach(members, draw(moving), moving, 160, sides):
        return None
    merged = [*sites[:-2], rect(u + 25, 62, 59, 50), rect(u + 27, 64, 38, 44)]
    sides.near = True
    sides.samples = 2
    sides.last = [u + 48, u + 56]
    sides.seen_ms = 220
    if fault == "bad_edge":
        sides.invalid = True
    if fault == "extra":
        merged.append(rect(u + 6, 120))
    if fault == "partial_peer":
        merged.pop(1)
    if fault == "extra_near":
        merged.append(rect(34, 68))
    if fault == "no_combined":
        merged.pop(-2)
    if fault == "different_origin":
        sides.starts[1] += 4
    if fault == "rival":
        merged.append(rect(u + 20, 55, 65, 50))
    pic = draw(merged)
    if fault == "scene":
        pic[:15] = 140
    if fault == "pixel":
        pic[82, 48, 1] ^= 1
    if fault == "band":
        pic[76, 29, 1] ^= 1
    if fault == "occluded":
        pic[62:84, 27:40] = 0
    if fault == "no_rear":
        merged.pop(0)
    if fault == "motion":
        members[0].status = "moved"
    if fault == "projection_after":
        members[-2].velocity = (-3, 0) if not transpose else (0, -3)
    assert not guard.check(members, pic, merged, 220, sides, 220)
    if fault == "timeout":
        final_ms = 475
    else:
        final_ms = 358
    returning = [*sites[:-2], rect(u, 58), rect(v, 72)]
    if fault == "hold":
        returning = merged
    if fault == "missing_middle":
        returning.pop()
    intermediate = draw(returning)
    if fault == "middle_pixel":
        intermediate[85, 50, 0] ^= 1
    if fault == "reverse_clock":
        final_ms = 280
    if fault == "renew":
        sides.seen_ms = 280
    if fault == "crossed":
        sides.crossed = True
    assert not guard.check(members, intermediate, returning, 290, sides, 220)
    final = sites[:]
    if fault == "last_peer":
        final.pop()
    if fault == "final_extra":
        final.append(rect(v - 5, 70))
    if fault == "replace":
        final[0] = rect(33)
    image = draw(final)
    if fault == "mutated":
        image[70:100, v + 2 : v + 36] = 255
    if fault == "late_scene":
        image[-2:] = 23
    return guard.check(members, image, final, final_ms, sides, 220)


@pytest.mark.parametrize("count", [4, 5, 8])
@pytest.mark.parametrize("transpose", [False, True])
def test_only_fresh_unordered_regions_return(count, transpose):
    result = run(transpose=transpose, count=count)
    assert result and len(result) == count - 1 and len(set(result)) == count - 1


@pytest.mark.parametrize(
    "fault",
    [
        "non_direct",
        "untracked",
        "missing",
        "nonunique",
        "empty_patch",
        "target_switched",
        "projected",
        "bad_edge",
        "extra",
        "partial_peer",
        "extra_near",
        "no_combined",
        "different_origin",
        "rival",
        "scene",
        "pixel",
        "band",
        "occluded",
        "no_rear",
        "motion",
        "projection_after",
        "timeout",
        "hold",
        "missing_middle",
        "middle_pixel",
        "reverse_clock",
        "renew",
        "crossed",
        "last_peer",
        "final_extra",
        "replace",
        "mutated",
        "late_scene",
    ],
)
def test_no_evidence_renewal(fault):
    assert run(fault) is None


@pytest.mark.parametrize(
    "fault",
    [
        "normal",
        "epoch",
        "seq",
        "time",
        "strict",
        "stale",
        "token",
        "lost",
        "no_evidence",
        "post_epoch",
        "post_gap",
        "post_skip",
        "post_expire",
        "post_end",
        "post_blank",
    ],
)
def test_outer_tracker_keeps_only_existing_reference(monkeypatch, fault):
    from freefall.perception.still_guard import StationaryReference

    tracking = StationaryReference()
    image = np.zeros((80, 280, 3), np.uint8)
    boxes = [(x, 15, x + 42, 65) for x in (12, 86, 161, 222)]
    data = [dict(box=b) for b in boxes]
    tracking.update(image, 100, 0, 1, data)
    assert len(tracking._members) == len(boxes)
    ids = {m.id for m in tracking._members}
    uid = tracking._members[0].id
    tracking._relation = dict(id=uid, seq=0, ms=90, kind="revealed", box=[20, 25, 52, 51])
    old = dict(tracking._relation)
    tracking._certainty = 0.73
    tracking._merged = 120
    tracking._still = Obj(check=lambda *a: boxes[1:], uid=uid, closed=False, pair=(2, 3), settling=set())
    tracking._owner = tracking._relation
    if fault == "token":
        tracking._relation = dict(old)
    if fault == "no_evidence":
        tracking._still = None

    def standard(self, *args):
        if fault == "lost":
            self._clear()
        if fault == "strict":
            self._merged = None

    monkeypatch.setattr(c.Constellation, "_associate", standard)
    if fault == "stale":
        tracking.ttl = 50
    out = tracking.update(
        image, 400 if fault == "time" else 180, int(fault == "epoch"), 3 if fault == "seq" else 2, data
    )
    tracks = {m.id for m in tracking._members}
    assert "stationary_reobserved" not in out
    if fault == "normal" or fault.startswith("post_"):
        assert out["target"] == uid and out["relation"] == old and out["confidence"] <= 0.73
        assert tracks & ids == {uid} and len(tracks) == len(ids)
        if fault.startswith("post_"):
            monkeypatch.undo()
            if fault == "post_expire":
                tracking.ttl = 140
            if fault == "post_end":
                tracking.end_selection()
            if fault == "post_blank":
                data = []
            current = tracking.update(
                image,
                480 if fault == "post_gap" else 240,
                int(fault == "post_epoch"),
                4 if fault == "post_skip" else 3,
                data,
            )
            assert current["target"] is None and current["box"] is None
    elif fault == "strict":
        assert tracks == ids
    else:
        assert not out["target"]
