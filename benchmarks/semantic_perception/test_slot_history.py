from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .slot_history import Callouts
    from .test_symbol_memory import scene
else:
    from slot_history import Callouts
    from test_symbol_memory import scene


def frame(n, *, final=False, epoch=1, duplicate=False):
    image, boxes = (
        scene((51, 150, 32, "stem"), (313, 160, 32, "stem" if duplicate else "bar"))
        if final
        else scene((92, 92, 45, "bar"), (224, 85, 23, "stem"))
    )
    image[210:245, 23:82] = (240, 80, 90)
    image[210:245, 123:182] = (30, 218, 110)
    return SimpleNamespace(image=image, stream="visible", epoch=epoch, seq=n, ms=n * 500), boxes


def request(boxes, value="08:25"):
    return dict(
        kind="request",
        subject=boxes[0],
        time=value,
        tag=[23, 210, 82, 245],
        relation=dict(op="after", other=boxes[1], steps=None),
    )


def collect(log, n=7, **kwargs):
    sample, boxes = frame(n, final=True, **kwargs)
    grid = dict(member_status="observed", members=boxes)
    axes = dict(status="observed", tag_boxes=[[123, 210, 182, 245], [23, 210, 82, 245]])
    return log.bind(sample, grid, axes)


def test_reidentify_embedded_symbol_and_header_after_reorder():
    log = Callouts()
    for n in range(1, 5):
        sample, boxes = frame(n)
        row = request(boxes) if n < 3 else dict(kind="change", subject=boxes[0], time="09:10")
        assert log.add(sample, [row]) == 1
        sample.image[:] = 0
    facts = collect(log)
    assert facts["records"] == [
        dict(kind="request", uid=1, time="08:25", tag=1, relation=dict(op="after", other=0, steps=None)),
        dict(kind="change", uid=1, time="09:10"),
    ]


@pytest.mark.parametrize("case", ["same_frame", "duplicate", "conflict", "epoch", "age", "out_of_order", "capacity"])
def test_stale_or_uncertain_readings_cannot_issue_facts(case):
    log = Callouts(capacity=1 if case == "capacity" else 12)
    first, boxes = frame(1)
    log.add(first, [request(boxes)] * (2 if case == "same_frame" else 1))
    if case != "same_frame":
        second, other = frame(1 if case == "out_of_order" else 2)
        log.add(second, [request(other, "18:25" if case == "conflict" else "08:25")])
    result = collect(log, 300 if case == "age" else 7, duplicate=case == "duplicate", epoch=2 if case == "epoch" else 1)
    assert result["status"] != "observed" and not result["records"]


def _readings(fault=None, *, dotted=False):
    log = Callouts()
    rng = np.random.default_rng(311)
    patch = rng.integers(0, 255, (32, 96), dtype=np.uint8)
    for n in (1, 2, 3):
        sample, boxes = frame(n)
        shaky = n == 1 or (fault == "repeated" and n == 2)
        numeric = "06:10" if shaky else "16:10"
        if fault == "different_digit" and shaky:
            numeric = "04:10"
        reading = dict(
            kind="change" if fault == "change" else "request",
            subject=boxes[0],
            excluded_times=[numeric],
        )
        proof = dict(
            raw=numeric[1:].replace(":", ".") if shaky else numeric,
            clipped=shaky and fault != "unclipped",
            patch=255 - patch if shaky and fault == "different_panel" else patch,
        )
        if dotted and not shaky:
            proof["raw"] = numeric.replace(":", ".")
            if not (n == 3 and fault == "unverified"):
                proof["verified_clock"] = numeric
            if n == 3 and fault == "wrong_clock":
                proof["verified_clock"] = "15:10"
            if n == 3 and fault == "wrong_raw":
                proof["raw"] = "16.12"
            if n == 3 and fault == "short":
                proof["raw"] = proof["raw"][1:]
        if not (fault == "single" and n == 3):
            log.add(sample, [reading], proofs=[proof])
    grid_frame, members = frame(7, final=True)
    grid = dict(shape=[2, 2], member_status="observed", members=members)
    axes = dict(
        status="observed",
        time_axis="col",
        times=["06:10" if fault == "in_range" else "14:10", "16:10"],
        time_boxes=[[10, 15, 30, 32], [120, 15, 140, 32]],
        repaired_indices=[0] if fault == "inferred" else [],
    )
    if fault == "partial":
        grid["shape"] = [2, 3]
    return log.bind(grid_frame, grid, axes)


def test_only_one_clipped_clock_on_the_same_panel_with_two_full_reads_and_a_complete_axis():
    assert _readings()["records"] == [dict(kind="request", uid=1, excluded_times=["16:10"])]
    assert _readings(dotted=True)["records"] == _readings()["records"]


@pytest.mark.parametrize("fault", ["unverified", "wrong_clock", "wrong_raw", "short"])
def test_dotted_time_cannot_corroborate_a_fragment_without_its_own_visual_proof(fault):
    assert not _readings(fault, dotted=True)["records"]


@pytest.mark.parametrize(
    "fault",
    [
        "repeated",
        "single",
        "unclipped",
        "different_panel",
        "different_digit",
        "change",
        "partial",
        "in_range",
        "inferred",
    ],
)
def test_inconsistent_exclusions_cannot_be_discarded_to_force_a_solution(fault):
    assert not _readings(fault)["records"]
    assert not _readings(fault, dotted=True)["records"]


def _growing_label(fault=None):
    log = Callouts()
    for n in (1, 2, 3):
        sample, boxes = frame(n)
        if fault == "delayed" and n > 1:
            sample.ms += 1700
        value = request(boxes, "20:01" if fault == "different_text" and n == 1 else "08:25")
        if fault == "change":
            value["kind"] = "change"
        if fault == "identity" and n == 1:
            value["subject"] = boxes[1]
            value.pop("relation")
        colored = np.full((36, 60, 3), (105, 199, 172), np.uint8)
        if fault != "plain":
            cv.rectangle(colored, (19, 9), (24, 27), (40, 116, 61), -1)
            cv.circle(colored, (37, 18), 7, (131, 62, 118), -1)
        if n == 1:
            if fault == "different_icon":
                colored = colored[:, ::-1].copy()
            if fault != "same_size":
                colored = cv.resize(colored, (50, 30), interpolation=cv.INTER_AREA)
        h, w = colored.shape[:2]
        sample.image[210 : 210 + h, 23 : 23 + w] = colored
        value["tag"] = [23, 210, 23 + w, 210 + h]
        log.add(sample, [value])
    resolved = [None, 1, 1]
    if fault == "missing":
        resolved[1] = None
    if fault == "conflict":
        resolved[1] = 0
    if fault == "late":
        resolved = [1, 1, None]
    with patch(Callouts.__module__ + ".TagMatcher") as match:
        match.return_value.side_effect = resolved
        return collect(log)


def test_only_a_redundant_initial_scale_transition_can_defer_to_two_verified_labels():
    assert _growing_label()["status"] == "observed"


@pytest.mark.parametrize(
    "fault",
    [
        "different_text",
        "different_icon",
        "plain",
        "change",
        "identity",
        "same_size",
        "missing",
        "conflict",
        "late",
        "delayed",
    ],
)
def test_unmatched_label_cannot_be_resolved_by_majority_or_position(fault):
    assert not _growing_label(fault)["records"]


def test_unreadable_revision_identity_invalidates_the_previous_record():
    log = Callouts()
    for n in (1, 2):
        sample, boxes = frame(n)
        log.add(sample, [request(boxes)])
    sample, boxes = frame(3)
    log.add(sample, [dict(kind="change", subject=[3, 3, 7, 7], tag=[123, 210, 182, 245])])
    assert collect(log)["status"] == "unresolved_revision"


def _shrinking_request(fault=None, *, rotate=False):
    """An independently measured subject and illustrated label shrink together."""
    history = Callouts()
    plate = np.full((60, 80, 3), (210, 197, 58), np.uint8)
    if fault != "plain":
        cv.rectangle(plate, (24, 20), (34, 39), (93, 14, 134), -1)
        cv.circle(plate, (48, 29), 8, (74, 107, 171), -1)
    for n in ((1, 2, 3, 4) if fault in ("intervening", "twice", "later_edit") else (1, 2, 3)):
        if n == 1 and fault == "single":
            continue
        end = n == 3 or (n == 4 and fault == "twice")
        scale = 0.8 if end else 1.0
        if end and fault == "epoch":
            assert history.resume(("visible", 1), ("visible", 2))
        sample, _ = frame(n, epoch=2 if end and fault == "epoch" else 1)
        radius = 40 if fault == "fixed_subject" else round(scale * 40)
        sample.image, boxes = scene((86, 95, radius, "stem" if end and fault == "other" else "bar"))
        tile = cv.resize(plate, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA)
        if end:
            if fault == "different_icon":
                tile = tile[:, ::-1].copy()
            if fault == "small_edit":
                cv.line(tile, (24, 22), (34, 22), (236, 251, 247), 1)
            if fault == "late":
                sample.ms += 3000
            yy, xx = np.indices(tile.shape[:2])
            side = (yy > 21 + xx * 0.1) if rotate else (xx > 25 + yy * 0.22)
            backing = np.where(side[:, :, None], [88, 91, 24], [18, 25, 235]).astype(np.uint8)
            if fault == "overpaint":
                backing[13:36, 25:40] = (18, 255, 24)
            if fault == "inside_only":
                backing[:] = (18, 25, 235)
                backing[13:36, 25:40] = (158, 121, 24)
            tile = cv.addWeighted(tile, 0.7, backing, 0.3, 0)
        h, w = tile.shape[:2]
        x, y = 86 + round(160 * scale) - w // 2, 95 + round(80 * scale) - h // 2
        if end and fault == "translated":
            x += w
        sample.image[y : y + h, x : x + w] = tile
        revision = (end and fault == "revision") or (n == 4 and fault == "later_edit")
        kind = "change" if revision else "request"
        tag = [x, y, x + w, y + h]
        value = "22:15" if end and fault == "predicate" else "07:25"
        assert history.add(sample, [dict(kind=kind, subject=boxes[0], time=value, tag=tag)]) == 1
    sample, members = frame(14, final=True, epoch=2 if fault == "epoch" else 1)
    sample.image[215:275, 20:100] = plate
    sample.image[215:275, 125:205] = (16, 12, 226) if fault != "competitor" else (150, 155, 84)
    axes = dict(status="observed", tag_boxes=[[20, 215, 100, 275], [125, 215, 205, 275]])
    return history.bind(sample, dict(member_status="observed", members=members), axes)


@pytest.mark.parametrize("rotate", [False, True])
def test_a_terminal_fade_can_be_redundant_but_never_counts_as_support(rotate):
    result = _shrinking_request(rotate=rotate)
    assert result["status"] == "observed"
    assert result["counts"] == {"request": 1}
    assert result["records"] == [dict(kind="request", uid=1, time="07:25", tag=0)]


@pytest.mark.parametrize(
    "fault",
    [
        "single", "plain", "fixed_subject", "other", "late", "epoch", "different_icon", "overpaint",
        "translated", "revision", "predicate", "competitor", "small_edit", "inside_only", "intervening",
        "twice", "later_edit",
    ],
)
def test_a_fade_does_not_excuse_new_evidence_or_an_unverified_reading(fault):
    result = _shrinking_request(fault)
    assert not result["records"]
