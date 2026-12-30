"""Synthetic, directly measured regions. No task labels, actions or destinations."""

import numpy as np
import pytest

from freefall.perception.still_guard import StationaryReference


def sequence(fault="", vertical=False):
    tracker = StationaryReference()
    sites = [(32 + i * 60, 65, 70 + i * 60, 109) for i in range(5)]
    if fault == "heterogeneous":
        sites[0] = (31, 64, 71, 110)
    if fault == "swept":
        sites[0], sites[2], sites[3] = sites[3], sites[0], sites[2]
    x, y, r, b = sites[0]
    marker = (x + 12, y + 18, r - 12, b - 12)

    def shift(box, dx=0, dy=0):
        x, y, r, b = box
        return x + dx, y + dy, r + dx, b + dy

    def frame(boxes, step=None):
        image = np.full((190, 412, 3), 30, np.uint8)
        for x, y, r, b in boxes:
            image[y:b, x:r] = (184, 133, 230)
            image[y + 6 : b - 6, x + 6 : r - 6] = (59, 84, 92)
        if step == "merge":
            boxes = [*sites[:-2], (boxes[-2][0], boxes[-2][1], boxes[-1][2], boxes[-1][3])]
            x, y, _, _ = boxes[-1]
            # One small, fully nested detail. A second plausible peer must veto.
            fragment = (x + 6, y + 9, x + 36, y + 44)
            if fault == "heterogeneous":
                # Fits the moving peers, even though it is small for the reference.
                fragment = (x + 6, y + 9, x + 38, y + 47)
            image[y + 9 : y + 44, x + 6 : x + 36] = 139
            boxes.append((x + 2, y + 8, x + 40, y + 52) if fault == "rival" else fragment)
            if fault == "occlusion":
                image[70:80, 40:50] = 0
            if fault == "outside":
                image[5, 5, 0] ^= 1
            if fault == "missing":
                boxes.pop(0)
        if step and fault == step:
            image[74, 30, 0] ^= 1
        if step == "anchor" and fault == "unaccounted":
            boxes = [*boxes, shift(sites[-1], 64)]
        if step == "separate" and fault == "extra":
            boxes = [*boxes, shift(sites[-1], 2)]
        if vertical:
            image = image.transpose(1, 0, 2).copy()
            boxes = [(y, x, b, r) for x, y, r, b in boxes]
        seq = len(result)
        epoch = int(step == "separate" and fault == "epoch")
        seq += int(step == "separate" and fault == "skip")
        stamp = seq * 65 + (260 if step == "separate" and fault == "timeout" else 0)
        packet = tracker.update(image, stamp, epoch, seq, [dict(box=q) for q in boxes])
        result.append(packet)

    result = []
    for lift in (0, 0, 20, 42, 42, 20, 0, 0, 0, 0, 0):
        boxes = [shift(sites[0], dy=-lift), *sites[1:]]
        frame([*boxes, marker] if lift == 42 else boxes)
    previous = {"same": (3, 4), "target": (0, 1)}.get(fault, (1, 2))
    frame([shift(box, dy=-7) if i in previous else box for i, box in enumerate(sites)])
    frame(sites, "anchor")
    a, b = sites[-2:]
    still = sites[:-2]
    if fault == "drifting":
        still[1] = shift(still[1], 2)
    frame([*still, shift(a, 9, -7), shift(b, -9, 7)], "approach")
    dx = (b[0] - a[0] - 8) // 2
    frame([*sites[:-2], shift(a, dx, -8), shift(b, -dx, 8)], "merge")
    frame(sites, "separate")
    return result[-4:]


@pytest.mark.parametrize("vertical", [False, True])
def test_different_pairs_in_adjacent_samples_keep_only_the_stationary_reference(vertical):
    before, approach, merging, after = sequence(vertical=vertical)
    assert [m["status"] for m in before["tracks"]].count("moved") == 2
    assert before["target"] == approach["target"] and before["target"]
    assert merging["reason"] == "overlap" and not merging["target"] and not merging["box"]
    assert after["target"] == before["target"]
    assert after["relation"] == before["relation"] and after["box"] == before["box"]
    assert after.get("stationary_reobserved") is True
    assert not any("stationary_reobserved" in row for row in (before, approach, merging))
    old = {m["id"] for m in before["tracks"]}
    assert old.intersection(m["id"] for m in after["tracks"]) == {before["target"]}
    assert after["stable_ms"] == 0 and 0 < after["confidence"] <= min(0.8, before["confidence"])


@pytest.mark.parametrize(
    "fault",
    [
        "target",
        "same",
        "unaccounted",
        "approach",
        "merge",
        "separate",
        "occlusion",
        "missing",
        "extra",
        "rival",
        "heterogeneous",
        "skip",
        "epoch",
        "timeout",
        "swept",
        "drifting",
        "outside",
    ],
)
def test_no_renewal_when_evidence_is_incomplete_or_contested(fault):
    before, _, _, after = sequence(fault)
    assert before["target"]
    assert after["target"] is None and after["box"] is None
    assert "stationary_reobserved" not in after
