"""Synthetic geometric identities with no external fixtures or model dependencies."""

from itertools import permutations

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.constellation import Constellation, _assign
from freefall.perception.side_motion import SideMotion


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


@pytest.mark.parametrize("length", [7, 9, 13])
@pytest.mark.parametrize("index", [0, 1, 2])
def test_opposite_trajectories_cross_a_stationary_member(length, index):
    points = [(190, 225), (310, 225), (430, 225)]
    tracker, seq, history = path(points, index, (0, -55))
    original = history[-1]["target"]
    assert original
    hidden = False
    for i in range(1, length + 5):
        t = min(i / length, 1)
        dx = round(120 * (1 - np.cos(t * np.pi)))
        lift = round(9 * np.sin(t * np.pi))
        shown = [(190 + dx, 225 - lift), points[1], (430 - dx, 225 + lift)]
        packet = tracker.update(paint(shown), (seq - 1) * 50 + i * 70, 0, seq - 1 + i)
        if packet["reason"] == "overlap":
            hidden = True
            assert not packet["target"] and not packet["box"] and not packet["confidence"]
            assert not any(m["box"] for m in packet["tracks"])
    assert hidden
    assert packet["target"] == original and packet["stable_ms"] >= 180
    assert center(packet["box"]) == pytest.approx(points[2 - index], abs=3)


def test_merged_tracks_do_not_survive_missing_screen_or_unbounded_overlap():
    points = [(180, 220), (300, 220), (420, 220)]
    for hidden in ([], [points[1]]):
        tracker, seq, history = path(points, 0, (0, 55))
        assert history[-1]["target"]
        for distance in (18, 48, 82):
            shown = [(180 + distance, 220), points[1], (420 - distance, 220)]
            tracker.update(paint(shown), seq * 50, 0, seq)
            seq += 1
        for _ in range(12):
            packet = tracker.update(paint(hidden), seq * 50, 0, seq)
            seq += 1
        packet = tracker.update(paint(points), seq * 50, 0, seq)
        assert not packet["target"] and not packet["relation"]


@pytest.mark.parametrize("count,steps", [(4, 9), (5, 11), (6, 8), (7, 13)])
@pytest.mark.parametrize("index", [0, 1])
def test_visible_edges_cross_a_dense_line_of_identical_objects(count, steps, index):
    points = [(int(330 + (i - (count - 1) / 2) * 76), 225) for i in range(count)]
    tracker, seq, history = path(points, index, (0, -52))
    ident = history[-1]["target"]
    assert ident
    covered = False
    for i in range(1, steps + 6):
        t = min(i / steps, 1)
        span = points[-1][0] - points[0][0]
        dx = round(span * (1 - np.cos(t * np.pi)) / 2)
        dy = round(9 * np.sin(t * np.pi))
        shown = [(points[0][0] + dx, 225 - dy), *points[1:-1], (points[-1][0] - dx, 225 + dy)]
        row = tracker.update(paint(shown), (seq - 1) * 50 + i * 75, 0, seq - 1 + i)
        if row["reason"] == "overlap":
            covered = True
            assert not row["box"] and not row["target"]
    assert covered and row["target"] == ident
    assert center(row["box"]) == pytest.approx(shown[index], abs=3)


@pytest.mark.parametrize("fault", ["reverse", "missing", "delay", "source"])
def test_evidence_against_a_crossing_vetoes_an_extrapolated_reunion(fault):
    points = [(254, 225), (330, 225), (406, 225)]
    tracker, seq, _ = path(points, 0, (0, -52))
    for i in range(1, 14):
        t = min(i / 8, 1)
        dx = round(76 * (1 - np.cos(t * np.pi)))
        if fault == "reverse":
            dx = min(dx, 152 - dx)
        dy = round(9 * np.sin(t * np.pi))
        shown = [(254 + dx, 225 - dy), points[1], (406 - dx, 225 + dy)]
        offset = int(i >= 5)
        row = tracker.update(
            paint(shown),
            (seq - 1) * 50 + i * 75 + 310 * offset * (fault == "delay"),
            offset * (fault == "source"),
            seq - 1 + i + offset * (fault == "missing"),
        )
        if i >= 5:
            assert not row["box"] and not row["target"]


def test_fragments_after_a_disputed_overlap_cannot_create_a_new_reveal():
    points = [(140 + 76 * j, 225) for j in range(6)]
    tracker, seq, _ = path(points, 0, (0, -52))
    for i in range(1, 19):
        t = min(i / 13, 1)
        dx = round(190 * (1 - np.cos(t * np.pi)))
        dx = min(dx, 380 - dx)
        dy = round(9 * np.sin(t * np.pi))
        shown = [(140 + dx, 225 - dy), *points[1:-1], (520 - dx, 225 + dy)]
        row = tracker.update(paint(shown), (seq - 1) * 50 + i * 75, 0, seq - 1 + i)
        if i >= 8:
            assert not row["relation"] and not row["target"]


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


def test_stable_partial_group_grows_before_indication():
    points = [(150, 100), (150, 200), (150, 300), (150, 400)]
    tracker = Constellation()
    for seq in range(12):
        shown = points[::2] if seq < 4 else points
        packet = tracker.update(paint(shown), seq * 60, 0, seq)
    assert len(packet["tracks"]) == len(points)
    for seq, shift in enumerate((20, 45, 60, 60), 12):
        shown = list(points)
        shown[1] = (150 + shift, 200)
        packet = tracker.update(paint(shown, [points[1]]), seq * 60, 0, seq)
    assert center(packet["box"]) == pytest.approx(shown[1], abs=3)


def test_multiple_displacements_are_not_an_indication_even_with_one_fragment():
    points = [(90, 180), (260, 180), (455, 180)]
    tracker = Constellation()
    for seq, shift in enumerate((0, 0, 20, 40, 60, 60, 60)):
        shown = [(90, 180 + shift), (260, 180 - shift), points[2]]
        packet = tracker.update(paint(shown, [points[0]]), seq * 50, 0, seq)
        assert not packet["relation"]


def test_subsequent_fragments_cannot_replace_a_committed_identity():
    points = [(90, 180), (260, 180), (455, 180)]
    tracker, seq, packets = path(points, 2, (0, 55))
    original = packets[-1]["relation"]
    assert original
    for shift in (20, 40, 58, 58, 58):
        shown = [(90, 180 + shift), *points[1:]]
        packet = tracker.update(paint(shown, [points[0]]), seq * 50, 0, seq)
        assert packet["relation"] == original
        seq += 1


def test_remote_occlusion_only_restores_target_after_full_group_recovery():
    points = [(110, 240), (350, 240), (470, 240), (590, 240)]
    tracker, seq, packets = path(points, 0, (0, 55))
    original = packets[-1]["relation"]
    assert original
    for shown in [points[:2]] * 6 + [points[:3]] * 3:
        packet = tracker.update(paint(shown), seq * 50, 0, seq)
        assert packet["relation"] == original
        assert packet["reason"] == "unresolved" and packet["stable_ms"] == 0
        assert not packet["box"] and not packet["target"]
        seq += 1
    for _ in range(6):
        packet = tracker.update(paint(points), seq * 50, 0, seq)
        seq += 1
    assert packet["target"] == original["id"] and packet["stable_ms"] >= 180
    assert len(packet["tracks"]) == len(points)
    assert center(packet["box"]) == pytest.approx(points[0], abs=3)


def _brief_remote_merge(axis, shape, fault=None):
    points = [(115 + 78 * i, 220) for i in range(6)] if not axis else [(300, 65 + 78 * i) for i in range(5)]
    target = 1 if fault == "participant" else len(points) - 1
    if fault == "near":
        points[0], target = (132, 220), 0
    tracker, seq, history = path(points, target, (56, 0) if axis else (0, -52), shape=shape)
    previous = history[-1]
    for step, (advance, lift) in enumerate([(7, 6), (46, 9), (78, 2)], start=1):
        current = list(points)
        for i, sign in [(1, 1), (2, -1)]:
            p = list(points[i])
            p[axis] += sign * advance
            p[1 - axis] -= sign * lift
            current[i] = tuple(p)
        colors = []
        if step == 2:
            if fault == "absent":
                current.pop()
            if fault == "moved":
                x, y = current[-1]
                current[-1] = (x + 12, y)
            if fault == "changed":
                colors = [(170, 80, 216)] * (len(current) - 1) + [(98, 220, 156)]
            if fault == "intruder":
                current.append((current[-1][0], current[-1][1] + 70))
        if step == 3 and fault == "incomplete":
            current.pop(0)
        if step == 3 and fault == "competitor":
            current.append((current[-1][0], current[-1][1] + 65))
        ms = 700 + step * 90 + (100 if step == 3 and fault == "late" else 0)
        packet = tracker.update(paint(current, colors=colors, shape=shape), ms, 0, seq)
        if step == 2:
            assert packet["reason"] == "overlap" and not packet["target"] and not packet["box"]
            if fault == "repeated":
                seq += 1
                assert not tracker.update(paint(current), ms + 40, 0, seq)["target"]
        seq += 1
    return tracker, points, previous, packet, ms, seq


@pytest.mark.parametrize("axis,shape", [(0, "rect"), (1, "ellipse")])
def test_only_an_independently_visible_reference_survives_a_remote_disputed_merge(axis, shape):
    tracker, points, previous, packet, ms, seq = _brief_remote_merge(axis, shape)
    assert packet["target"] == previous["target"] and packet["relation"] == previous["relation"]
    assert packet["stable_ms"] == 0
    assert {t["id"] for t in packet["tracks"]} & {t["id"] for t in previous["tracks"]} == {previous["target"]}
    # The reference must be free to move again and needs fresh stability.
    x, y = points[-1]
    points[-1] = (x + 15, y + 8)
    for i in range(5):
        packet = tracker.update(paint(points, shape=shape), ms + 70 * (i + 1), 0, seq + i)
        assert packet["target"] == previous["target"]
        assert center(packet["box"]) == pytest.approx(points[-1], abs=3)
        if not i:
            assert packet["moving"] and not packet["stable_ms"]
    assert packet["stable_ms"] >= 180


@pytest.mark.parametrize(
    "fault",
    ["participant", "near", "absent", "moved", "changed", "intruder", "incomplete", "competitor", "late", "repeated"],
)
def test_a_remote_merge_needs_isolation_and_fresh_evidence_in_every_frame(fault):
    _, _, _, packet, _, _ = _brief_remote_merge(0, "rect", fault)
    assert not packet["target"] and not packet["box"]


@pytest.mark.parametrize("fault", ["none", "lateral", "extra"])
def test_an_idle_edge_sample_can_tighten_only_on_the_complete_aligned_group(fault):
    tracker, points, _, _, ms, seq = _brief_remote_merge(0, "rect")
    initial = tracker._sides
    assert initial and initial.ids is None
    settled = points.copy()
    if fault == "lateral":
        x, y = settled[0]
        settled[0] = (x + 5, y)
    if fault == "extra":
        settled.append((320, 345))
    tracker.update(paint(settled), ms + 60, 0, seq)
    if fault != "none":
        assert tracker._sides is initial
        return
    shown = list(points)
    for i, sign in [(3, 1), (4, -1)]:
        x, y = points[i]
        shown[i] = x + sign * 7, y - sign * 4
    pic = paint(shown)
    assert not initial._ends(pic)
    tracker.update(pic, ms + 120, 0, seq + 1)
    assert tracker._sides.samples == 1 and tracker._sides.ids


def test_missing_target_cannot_be_rebound_by_layout_recovery():
    points = [(110, 240), (350, 240), (470, 240), (590, 240)]
    tracker, seq, packets = path(points, 0, (0, 55))
    assert packets[-1]["target"]
    for shown in [points[1:]] * 6 + [points] * 6:
        packet = tracker.update(paint(shown), seq * 50, 0, seq)
        assert not packet["box"] and not packet["target"]
        seq += 1
    assert not packet["relation"]


def test_lost_neighbor_projected_across_stationary_target_invalidates_identity():
    points = [(330, 240), (110, 240), (550, 240)]
    tracker, seq, packets = path(points, 0, (0, 55))
    assert packets[-1]["target"]
    for x in (135, 170, 210):
        packet = tracker.update(paint([points[0], (x, 240), points[2]]), seq * 50, 0, seq)
        seq += 1
    assert packet["relation"]
    for _ in range(6):
        packet = tracker.update(paint([points[0], points[2]]), seq * 50, 0, seq)
        seq += 1
    assert not packet["relation"] and not packet["box"]


def test_moving_before_lost_members_rejoin_invalidates_identity():
    points = [(110, 240), (350, 240), (470, 240)]
    tracker, seq, packets = path(points, 0, (0, 55))
    assert packets[-1]["target"]
    for _ in range(6):
        packet = tracker.update(paint(points[:2]), seq * 50, 0, seq)
        seq += 1
    assert packet["relation"] and packet["reason"] == "unresolved"
    packet = tracker.update(paint([(130, 240), points[1]]), seq * 50, 0, seq)
    assert not packet["relation"] and not packet["box"]


def test_selection_change_clears_previous_relation_and_layout():
    tracker, seq, packets = path([(140, 200), (340, 200)], 0, (0, 55))
    old_ids = {t["id"] for t in packets[-1]["tracks"]}
    assert packets[-1]["target"]
    tracker.end_selection()
    new_points = [(340, 84), (340, 200), (340, 316)]
    packet = tracker.update(paint(new_points), seq * 50, 0, seq)
    assert not packet["relation"] and not packet["box"]
    assert len(packet["tracks"]) == len(new_points)
    assert not old_ids.intersection(t["id"] for t in packet["tracks"])


def test_immediate_feedback_does_not_seed_a_later_independent_request():
    points = [(125, 215), (305, 215), (485, 215)]
    tracker, seq, _ = path(points, 0, (0, -55))
    tracker.end_selection()
    for index, offsets in [(0, [9, 41, 54, 54, 39, 13, 0] + [0] * 6), (1, [0, 19, 45, 55, 55, 42, 0, 0])]:
        for shift in offsets:
            moved = points.copy()
            x, y = points[index]
            moved[index] = (x, y - shift)
            row = tracker.update(paint(moved, [points[index]] if shift else []), seq * 60, 0, seq)
            if not index:
                assert row["relation"] is None
            seq += 1
    assert center(row["box"]) == pytest.approx(points[1], abs=3)


def test_geometry_can_rearm_the_edge_sensor_without_claiming_a_stable_target():
    points = [(135, 225), (225, 225), (315, 225), (405, 225), (495, 225)]
    tracker, seq, _ = path(points, 0, (0, -52))
    for i in range(1, 12):
        t = i / 11
        dx = round(180 * (1 - np.cos(t * np.pi)))
        dy = round(9 * np.sin(t * np.pi)) or 2
        shown = [(135 + dx, 225 - dy), *points[1:-1], (495 - dx, 225 + dy)]
        packet = tracker.update(paint(shown), 700 + (i * 65), 0, seq)
        seq += 1
    assert packet["target"] and packet["moving"] and packet["stable_ms"] == 0
    assert tracker._sides is not None


def test_deceleration_after_separation_does_not_invent_a_second_overlap():
    points = [(110 + 100 * j, 225) for j in range(5)]
    tracker, seq, history = path(points, 1, (0, -52))
    original = history[-1]["target"]
    for dx, dy in [(11, 6), (62, 9), (142, 9), (192, 6), (200, 1), (200, 0), (200, 0), (200, 0)]:
        shown = [points[0], (210 + dx, 225 - dy), points[2], (410 - dx, 225 + dy), points[-1]]
        row = tracker.update(paint(shown), (seq - 14) * 70 + 700, 0, seq)
        seq += 1
        if dx == 200:
            assert row["target"] == original
            assert center(row["box"]) == pytest.approx(shown[1], abs=3)


@pytest.mark.parametrize("spans", [[10, 101, 326, 415, 425], [16, 213, 384, 425]])
def test_rapid_crossing_observed_on_both_sides(spans):
    points = [(112 + 85 * j, 225) for j in range(6)]
    tracker, seq, history = path(points, 0, (0, -52))
    for i, dist in enumerate(spans + [425] * 4):
        lift = 9 if dist < 425 else 0
        shown = [(points[0][0] + dist, 225 - lift), *points[1:-1], (points[-1][0] - dist, 225 + lift)]
        row = tracker.update(paint(shown), 700 + (i + 1) * 90, 0, seq + i)
    assert history[-1]["target"] and row["target"] == history[-1]["target"]
    assert center(row["box"]) == pytest.approx(points[-1], abs=3)


@pytest.mark.parametrize("index", [0, 1, 3, 5])
@pytest.mark.parametrize("direction", [-1, 1])
def test_first_visible_fragments_closer_to_bystanders_than_to_origins(index, direction):
    points = [(120 + 76 * j, 225) for j in range(6)]
    tracker, seq, history = path(points, index, (0, -52))
    distances = [52, 136, 209, 267, 304, 304, 304, 304]
    for i, d in enumerate(distances):
        y = direction * 11 if d < distances[-1] else 0
        shown = list(points)
        shown[1] = (196 + d, 225 + y)
        shown[5] = (500 - d, 225 - y)
        row = tracker.update(paint(shown), 700 + (i + 1) * 85, 0, seq + i)
        if d < 267:
            assert not row["target"] and not row["box"]
    assert history[-1]["target"] and row["target"] == history[-1]["target"]
    assert center(row["box"]) == pytest.approx(shown[index], abs=3)


def test_vacated_origins_do_not_prove_a_crossing_on_their_own():
    points = [(120 + 76 * j, 225) for j in range(6)]
    tracker, seq, _ = path(points, 1, (0, -52))
    for i, d in enumerate([52, 136, 52, 0, 0, 0, 0, 0, 0, 0]):
        y = 11 if d else 0
        shown = list(points)
        shown[1] = (196 + d, 225 + y)
        shown[5] = (500 - d, 225 - y)
        row = tracker.update(paint(shown), 700 + (i + 1) * 85, 0, seq + i)
        assert not row["target"] and not row["box"]


@pytest.mark.parametrize("index", [0, 1, 4, 5])
def test_only_two_samples_tightly_overlapping_bystanders(index):
    points = [(120 + 78 * j, 225) for j in range(6)]
    tracker, seq, history = path(points, index, (0, -52))
    for i, d in enumerate([78, 312, 390, 390, 390, 390]):
        y = 11 if d < 390 else 0
        shown = [(120 + d, 225 - y), *points[1:-1], (510 - d, 225 + y)]
        row = tracker.update(paint(shown), 700 + (i + 1) * 85, 0, seq + i)
        if d < 390:
            assert not row["target"] and not row["box"]
    assert row["target"] and row["target"] == history[-1]["target"]
    assert center(row["box"]) == pytest.approx(shown[index], abs=3)


@pytest.mark.parametrize("bad", ["more", "global", "partial", "distant"])
def test_origin_evidence_requires_isolated_changes(bad):
    points = [(120 + 78 * j, 225) for j in range(6)]
    tracker, _, _ = path(points, 0, (0, -52))
    sample = SideMotion.measure(tracker._members, paint(points))
    image = paint(points[1:-1])
    contacts = [198, 432]
    assert len(sample._departures(image, contacts)) == 2
    if bad == "more":
        image = paint(points[1:3] + points[4:-1])
    elif bad == "global":
        image = 255 - image
    elif bad == "partial":
        image = paint(points[1:])
    else:
        image[200:250, 250:276] = 0
    assert not sample._departures(image, contacts)


def _uneven_edges(vertical, fault=None):
    """A short outline exposes background inside the line's common border."""
    points = [(100 + i * 90, 220) for i in range(6)]

    def scene(d, dy, merged=False):
        pic = np.full((430, 680, 3), 35, np.uint8)
        boxes = []
        for i, (x, y) in enumerate(points):
            direction = 1 if i == 0 else -1 if i == len(points) - 1 else 0
            x += direction * d
            y -= direction * dy
            box = (x - 32, y - 30, x + 32, y + 30 - 2 * bool(direction))
            pic[box[1] : box[3], box[0] : box[2]] = (170, 205, 155)
            boxes.append(box)
        if merged:
            for k in (0, -1):
                j = min(range(1, len(points) - 1), key=lambda idx: abs(center(boxes[k])[0] - points[idx][0]))
                x, y, r, b = boxes[k]
                a, c, u, v = boxes[j]
                boxes[j] = (min(x, a), min(y, c), max(r, u), max(b, v))
            boxes = boxes[1:-1]
        if dy == 0 and fault == "unclean":
            pic[248:250, 68:132] = 120
        if (dy == 0 and fault == "unverified") or (dy == 4 and fault == "extra"):
            boxes.append((280, 85, 344, 145))
        if dy == 4:
            if fault == "third":
                pic[250:252, 300:340] = 174
            if fault == "absent":
                pic[250:252, 68:132] = 35
            if fault == "narrow":
                pic[250:252, 74:132] = 35
            if fault == "changed":
                pic[190:250, 248:312] -= 40
            if fault == "incomplete":
                boxes.pop(2)
        if vertical:
            pic = pic.transpose(1, 0, 2).copy()
            boxes = [(y, x, b, r) for x, y, r, b in boxes]
        return pic, [dict(box=box) for box in boxes]

    tracker = Constellation()
    image, objects = scene(0, 0)
    tracker.update(image, 0, 0, 0, objects)
    tracker._relation = dict(id=tracker._members[0].id, seq=0, ms=0, kind="revealed")
    tracker._certainty = 1.0
    for q, (d, dy) in enumerate([(0, 0), (64, 8), (340, 10), (0 if fault == "reverse" else 450, 4)], 1):
        pic, objects = scene(d, dy, q in (2, 3))
        sides = tracker._sides
        if q == 4 and fault == "broken":
            missing, fragments = scene(340, 10, True)
            missing[250:] = 35
            assert not tracker.update(missing, 310, 0, q, fragments)["target"]
        ms = q * 90 + 125 * (q == 4 and fault == "late")
        result = tracker.update(pic, ms, 0, q + (q == 4 and fault in ("broken", "gap")), objects)
        if q in (2, 3):
            assert result["reason"] == "overlap" and not result["box"]
    assert sides.crossed and sides.samples == 2 and not sides._ends(pic)
    return result


@pytest.mark.parametrize("vertical", [False, True])
def test_local_exterior_pixels_must_meet_the_full_strip_threshold_after_crossing(vertical):
    result = _uneven_edges(vertical)
    assert result["target"] == result["relation"]["id"]
    assert center(result["box"]) == ((215, 550) if vertical else (550, 215))
    assert result["moving"] and result["stable_ms"] == 0


@pytest.mark.parametrize(
    "fault",
    [
        "unclean",
        "unverified",
        "extra",
        "third",
        "absent",
        "narrow",
        "changed",
        "incomplete",
        "reverse",
        "late",
        "gap",
        "broken",
    ],
)
def test_one_live_side_cannot_resolve_a_disputed_pair_without_local_confirmation(fault):
    result = _uneven_edges(False, fault)
    assert not result["target"] and not result["box"]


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


def _partial_inversion(vertical=False, reflected=False, fault=None):
    """Two directly observed peers meet, and one emerging fringe is narrow."""
    tracker = Constellation()
    steps = [(0, 0, 0), (0, 0, 0), (9, 8, 7), (58, 11, 10), (87, 5, 5)]
    for q, (travel, up, down) in enumerate(steps):
        image = np.full((360, 560, 3), 30, np.uint8)
        boxes = []
        if q == 3 and fault == "approach":
            travel = 42
        for j, x in enumerate((76, 180, 276, 410)):
            y, end = 120, 200
            if j == 1:
                x += travel
                y += 2 + down
                end += down
            if j == 2:
                x -= travel
                y -= up
                end -= up
            if q == 4 and j == 3 and fault == "bystander":
                x -= 5
            boxes.append((x - 32, y, x + 32, end))
            image[y + 5 : end, x - 32 : x + 32] = (141, 190, 163)
            image[y + 3 : y + 5, x - 20 : x + 20] = (141, 190, 163)
            image[y : y + 3, x - 3 : x + 3] = (141, 190, 163)
            image[y + 26 : y + 38, x - 23 : x + 23] = (202, 122, 91)
        if q < 2 and fault == "unclean":
            image[120:122, 148:212] = 85
        if q == 2 and fault == "approach_rival":
            boxes.append((308, 55, 372, 135))
        if q == 3:
            a, b = boxes[1:3]
            boxes[1:3] = [(min(a[0], b[0]), min(a[1], b[1]), max(a[2], b[2]), max(a[3], b[3]))]
            if fault == "merge_rival":
                boxes.append((308, 55, 372, 135))
            if fault == "nested_peer":
                boxes.append((201, 122, 255, 190))
            if fault == "missing_during_merge":
                boxes.pop()
            if fault == "unobserved_merge":
                boxes.pop(1)
        if q == 4:
            if fault == "rival":
                image[118:120, 380:403] = 189
            if fault == "no_strong_column":
                image[115:118] = 30
            if fault == "other_side":
                image[200:] = 30
            if fault == "weak":
                image[118:120, :186] = image[118:120, 192:] = 30
            if fault == "new":
                boxes.append((308, 55, 372, 135))
            if fault == "missing":
                boxes.pop()
            if fault == "appearance":
                image[140:176, 168:201] = 31
            if fault == "overlap":
                boxes[1] = (215, 127, 279, 205)
        if reflected:
            image = image[::-1].copy()
            boxes = [(x, len(image) - b, r, len(image) - y) for x, y, r, b in boxes]
        if vertical:
            image = image.transpose(1, 0, 2).copy()
            boxes = [(y, x, b, r) for x, y, r, b in boxes]
        if q == 4:
            sides = tracker._sides
            assert sides and sides.samples == 2 and not sides.crossed and not sides._ends(image)
        result = tracker.update(
            image,
            q * 75 + (130 if fault == "late" and q == 4 else 0),
            int(fault == "epoch" and q == 4),
            q + int(fault == "gap" and q == 4),
            [{"box": b} for b in boxes],
        )
        if q == 0:
            owner = next(m.id for m in tracker._members if m.box == boxes[2])
            tracker._relation = {"id": owner, "seq": 0, "ms": 0, "kind": "revealed"}
            tracker._certainty = 1
        if q == 3:
            assert result["reason"] == "overlap" and not result["box"]
    return result, owner, boxes[2]


@pytest.mark.parametrize("vertical", [False, True])
@pytest.mark.parametrize("reflected", [False, True])
def test_narrow_fringe_can_finish_a_directly_observed_partial_inversion(vertical, reflected):
    result, owner, box = _partial_inversion(vertical, reflected)
    assert result["target"] == owner and result["box"] == list(box)
    assert result["moving"] and result["stable_ms"] == 0 and result["confidence"] <= 0.8


@pytest.mark.parametrize(
    "fault",
    [
        "approach",
        "bystander",
        "unclean",
        "rival",
        "no_strong_column",
        "weak",
        "other_side",
        "new",
        "missing",
        "appearance",
        "overlap",
        "late",
        "epoch",
        "gap",
        "approach_rival",
        "merge_rival",
        "nested_peer",
        "missing_during_merge",
        "unobserved_merge",
    ],
)
def test_partial_inversion_needs_complete_uncontested_evidence(fault):
    result, *_ = _partial_inversion(fault=fault)
    assert not result["target"] and not result["box"]
