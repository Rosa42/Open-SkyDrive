"""Synthetic geometric identities with no external fixtures or model dependencies."""

from itertools import permutations

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.constellation import Constellation, _assign


def paint(points, marks=(), *, colors=(), shape="rect"):
    image = np.full((480, 660, 3), 44, np.uint8)
    for x, y in marks:
        cv.circle(image, (x, y), 9, (224, 174, 80), -1)
    for j, (x, y) in enumerate(points):
        color = colors[j % len(colors)] if colors else (170, 80, 216)
        if shape == "rect":
            cv.rectangle(image, (x - 26, y - 22), (x + 26, y + 22), color, -1)
        else:
            cv.ellipse(image, (x, y), (27, 22), 0, 0, 360, color, -1)
    return image


def center(box):
    return (box[0] + box[2]) / 2, (box[1] + box[3]) / 2


def path(points, index, delta, **kwargs):
    tracker = Constellation()
    seq = 0
    packets = []
    for amount in (0, 0, 0.3, 0.6, 1.0, 1.0, 1.0, 0.6, 0.3, 0, 0, 0, 0, 0, 0):
        x, y = points[index]
        moved = list(points)
        moved[index] = x + round(amount * delta[0]), y + round(amount * delta[1])
        image = paint(moved, [points[index]] if amount else [], **kwargs)
        packets.append(tracker.update(image, seq * 50, 0, seq))
        seq += 1
    return tracker, seq, packets


@pytest.mark.parametrize(
    "points,member,delta,shape",
    [
        ([(130, 200), (300, 200)], 0, (0, 52), "rect"),
        ([(88, 120), (186, 120), (284, 120), (382, 120)], 2, (0, -57), "ellipse"),
        ([(120, 88), (120, 190), (120, 302)], 1, (60, 0), "rect"),
        ([(96, 96), (174, 174), (252, 252), (330, 330), (408, 408)], 3, (-45, 45), "rect"),
    ],
)
def test_discover_direction_scale_free_relation(points, member, delta, shape):
    _, _, packets = path(points, member, delta, shape=shape, colors=[(200, 130, 90), (72, 187, 228), (152, 104, 235)])
    assert len(packets[0]["tracks"]) == len(points)
    assert not packets[0]["target"]
    packet = packets[-1]
    assert packet["target"] and packet["confidence"] > 0.5
    assert center(packet["box"]) == pytest.approx(points[member], abs=3)
    assert packet["relation"]["id"] == packet["target"]
    assert packet["stable_ms"] >= 180 and not packet["moving"]


@pytest.mark.parametrize("length,lift", [(18, 43), (8, 15), (17, 8)])
def test_intersecting_paths_and_direction_change(length, lift):
    points = [(138, 225), (312, 225), (485, 225)]
    tracker, seq, packets = path(points, 0, (0, -54))
    ident = packets[-1]["target"]
    assert ident
    for i in range(1, length + 1):
        x = round(174 * i / length)
        y = round(lift * np.sin(i * np.pi / length))
        positions = [(138 + x, 225 - y), (312 - x, 225 + y), points[2]]
        packet = tracker.update(paint(positions), seq * 50, 0, seq)
        if packet["target"] is not None:
            assert packet["target"] == ident
            assert center(packet["box"]) == pytest.approx(positions[0], abs=5)
        else:
            assert packet["box"] is None and not packet["confidence"]
        seq += 1
    assert packet["target"] == ident


def test_exposure_cannot_refresh_its_own_expiration():
    tracker = Constellation(ttl_ms=180)
    observed = []
    for seq, shift in enumerate([0, 20, 40, 55, 55, 55, 55, 55, 55, 55]):
        objects = [(120, 240 - shift), (360, 240)]
        pic = paint(objects, [(120, 240)] if shift else [])
        observed.append(tracker.update(pic, seq * 60, 0, seq)["target"])
    assert any(observed) and not any(observed[-3:])


def test_momentary_overlap_no_emitted_predictions():
    tracker, seq, packets = path([(125, 215), (295, 215)], 0, (0, -55))
    ident = packets[-1]["target"]
    assert ident
    touched = False
    for x in (150, 180, 210, 240, 270):
        packet = tracker.update(paint([(x, 215), (420 - x, 215)]), seq * 50, 0, seq)
        seq += 1
        if x == 210:
            assert packet["box"] is None and not packet["confidence"]
            touched = True
    assert touched and packet["target"] == ident
    assert center(packet["box"]) == pytest.approx((270, 215), abs=3)


def test_unmarked_motion_and_nonunique_indications_are_unknown():
    tracker = Constellation()
    starts = [(120, 240), (260, 240), (420, 240)]
    for seq, d in enumerate((0, 0, 18, 32, 54, 54, 54, 54)):
        frame = paint([(x, y - d) for x, y in starts], starts[:2] if d else [])
        assert tracker.update(frame, seq * 60, 1, seq)["target"] is None


def test_ambiguous_empty_frame_cannot_keep_previous_box():
    tracker, seq, packets = path([(130, 200), (300, 200)], 0, (0, 55))
    assert packets[-1]["target"]
    for s in range(seq, seq + 5):
        out = tracker.update(paint([]), s * 50, 0, s)
        assert out["box"] is None and out["target"] is None
    assert tracker.update(paint([(130, 200), (300, 200)]), (seq + 5) * 50, 0, seq + 5)["target"] is None


@pytest.mark.parametrize("ds,de,delay", [(1, 0, 0), (0, 1, 0), (0, 0, 300)])
def test_gaps_and_source_changes_are_unknown(ds, de, delay):
    points = [(125, 215), (295, 215)]
    tracker, seq, packets = path(points, 1, (0, 50))
    assert packets[-1]["target"]
    out = tracker.update(paint(points), seq * 50 + delay, de, seq + ds)
    assert out["target"] is None and out["reason"] == "discontinuity"


def test_assignment_agrees_with_exhaustive_tiny_instances():
    rng = np.random.default_rng(3)
    for n in range(1, 5):
        costs = rng.uniform(size=(n, n + 2)).tolist()
        indices, value = _assign(costs)
        expected = min(sum(costs[i][k] for i, k in enumerate(choice)) for choice in permutations(range(n + 2), n))
        assert len(set(indices)) == n
        assert value == pytest.approx(expected)
