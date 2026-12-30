"""One-shot visual evidence after a confirmed release. No devices or models."""

from copy import deepcopy
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.released_text import ReleasedText
from freefall.perception.semantic import SemanticStream

if __package__:
    from . import agent
    from .continuous_target import locate, occluded_request
else:
    import agent
    from continuous_target import locate, occluded_request


QUERY = "Follow Aster"
PLAN = dict(targets=["Aster", "Birch"], release=["Cancel"], avoid=["private"])


def scene(*xs, second="73Q9"):
    image = np.full((128, 460, 3), 25, np.uint8)
    for i, x in enumerate(xs):
        panel = image[24:104, x : x + 160]
        panel[:] = (210, 180, 130)
        for y, line in ((28, "Aster"), (64, second if i == len(xs) - 1 else "73Q9")):
            cv.putText(panel, line, (10, y), cv.FONT_HERSHEY_SIMPLEX, 0.75, (8, 8, 8), 2)
    return image


def rect(x):
    return [x, 24, x + 160, 104]


def pressed(*, with_stream=False):
    # The reader finishes on a later frame. The real stream has to bind both
    # lines before the press, including their actual confidence and timestamp.
    regions = [dict(box=rect(10))]
    stream = SemanticStream("camera", detector=lambda image, limit: regions)
    first = scene(10)
    stream.feed(first, 100)
    sample = stream.sample(first)
    rows = [dict(text=txt, confidence=0.94, box=[15, y, 110, y + 28]) for txt, y in (("Aster", 29), ("73Q9", 65))]
    regions[0]["box"] = rect(21)
    stream.feed(scene(21), 200)
    stream.annotate(sample, rows, kind="text")
    image = scene(33)
    regions[0]["box"] = rect(33)
    state = stream.feed(image, 300)
    match = locate(state, PLAN["targets"], QUERY)
    assert match and len(state["objects"][0]["text_rows"]) == 2
    if with_stream:
        return image, state, match, stream, regions
    return image, state, match


def frame(seq, x, **changes):
    obj = dict(
        id=7,
        status="appeared" if seq == 33 else "moved",
        since=33,
        text="",
        box=rect(x),
        evidence={},
    )
    state = dict(
        stream="camera",
        width=460,
        height=128,
        epoch=1,
        phase="changing",
        reset=None,
        seq=seq,
        ms=100 * (seq + 1),
        expires_ms=100 * (seq + 1) + 150,
        regions=[dict(box=rect(x))],
        objects=[obj],
    )
    return {**state, **changes}


def released():
    tool = ReleasedText()
    assert tool.remember(*pressed(), 5, 305)
    assert tool.release(frame(32, 66, objects=[]), 5, QUERY, 3305)
    return tool


@pytest.mark.parametrize("case", ["ok", "denied", "ambiguous", "onset", "revised", "conflict", "wait"])
def test_receipt_and_fresh_decision_scope_required(monkeypatch, case):
    sentence = SimpleNamespace(text=QUERY, id=1, end_ms=240, final=True)
    speech = SimpleNamespace(ready=True, sentences=[sentence], current=sentence, revision=5)
    controller = agent.Controller("Follow a named object.", None, None, speech)
    controller.gesture = PLAN
    key = ("speech", "Aster", QUERY)
    controller.tracking_choices[key] = dict(selection="follow", review=False, decision_id=1)
    image, controller.latest, _ = pressed()
    monkeypatch.setattr(agent, "now", lambda: controller.latest["ms"] + 8)
    try:
        command = controller._follow_request(controller.latest, image)
        assert command["op"] == "follow"
        controller.receipt(command, sent=True)
        controller.latest = frame(32, 66, objects=[])
        controller.follow = None
        reason = "tracking_ambiguous" if case == "ambiguous" else "tracking_expired"
        controller.receipt(dict(op="release", reason=reason), sent=case != "denied")
        controller.latest = frame(33, 240)
        assert controller._follow_request(controller.latest, scene(240)) is None
        controller.latest = frame(34, 225)
        if case == "revised":
            speech.revision += 1
        if case == "onset":
            speech.ready = False
        if case == "conflict":
            controller.latest["objects"].append(dict(id=4, text="Cancel", box=[0, 2, 40, 15], status="tracked"))
        if case == "wait":
            controller.tracking_choices[key] = dict(selection="wait", review=False)
        proposal = controller._follow_request(controller.latest, scene(225))
        if case == "ok":
            assert proposal["target"] == 7 and proposal["points"] == [agent.center(rect(225))]
            assert "text_rows" not in controller.latest["objects"][0]
            assert controller.proposed["grant"] == controller.tracking_choices[key]
        else:
            assert proposal is None and controller.proposed is None
    finally:
        controller.close()


def test_two_new_frames_supply_current_evidence_exactly_once():
    tool = released()
    assert tool.observe(scene(240), frame(33, 240), 5, QUERY, 3410) is None
    current = frame(34, 225)
    original = deepcopy(current)
    updated, expected = tool.observe(scene(225), current, 5, QUERY, 3510)
    assert current == original
    assert expected == dict(target=7, source="speech", label="Aster", evidence=QUERY)
    assert locate(updated, PLAN["targets"], QUERY) == expected
    assert occluded_request(updated, PLAN, expected, rect(225), QUERY)
    obj = updated["objects"][0]
    assert obj["box"] == rect(225)
    assert [r["box"][0] for r in obj["text_rows"]] == [230, 230]
    assert "moving_text" not in obj["evidence"]
    assert obj["evidence"]["relocated_text"]["source_seq"] == 0
    assert obj["evidence"]["relocated_text"]["seq"] == 34
    assert not tool.observe(scene(225), current, 5, QUERY, 3510)
    assert not tool.remember(scene(225), updated, expected, 5, 3510)
    tool.clear()
    assert not tool.remember(*pressed(), 5, 305)
    assert tool.remember(*pressed(), 6, 305)


def test_stream_loses_the_original_container_and_detects_a_new_one_without_ocr_injection():
    image, state, match, stream, regions = pressed(with_stream=True)
    tool = ReleasedText()
    assert tool.remember(image, state, match, 5, 305)
    regions.clear()
    for ms in range(400, 3400, 100):
        state = stream.feed(scene(), ms)
    assert not state["objects"]
    assert tool.release(state, 5, QUERY, 3310)
    regions.append(dict(box=rect(260)))
    image = scene(260)
    first = stream.feed(image, 3400)
    assert not tool.observe(image, first, 5, QUERY, 3405)
    regions[0]["box"] = rect(240)
    image = scene(240)
    second = stream.feed(image, 3500)
    view, expected = tool.observe(image, second, 5, QUERY, 3505)
    assert expected["target"] != match["target"]
    assert locate(view, PLAN["targets"], QUERY) == expected
    assert not locate(second, PLAN["targets"], QUERY)
    assert not locate(stream.feed(scene(240), 3600), PLAN["targets"], QUERY)


def test_temporary_view_preserves_conflicting_visible_evidence_for_the_callers_authorization():
    tool = released()
    assert not tool.observe(scene(240), frame(33, 240), 5, QUERY, 3410)
    current = frame(34, 225)
    current["objects"].append(dict(id=12, box=[25, 40, 85, 55], text="Cancel", status="observed"))
    view, expected = tool.observe(scene(225), current, 5, QUERY, 3510)
    assert not locate(view, PLAN["targets"], QUERY, excluded=PLAN["release"])
    assert not occluded_request(view, PLAN, expected, rect(225), QUERY)


@pytest.mark.parametrize(
    "fault", ["screen", "different", "stale", "synthetic", "future", "weak", "missing", "duplicate", "overlap", "one"]
)
def test_remember_requires_original_accepted_independent_binding(fault):
    image, state, match = pressed()
    obj = state["objects"][0]
    rows = obj["text_rows"]
    if fault == "screen":
        match["source"] = "screen"
    if fault == "different":
        match["label"] = "Birch"
    if fault == "stale":
        obj["evidence"]["moving_text"]["ms"] = state["ms"] - 2600
    if fault == "synthetic":
        obj["evidence"].clear()
    if fault == "future":
        obj["evidence"]["moving_text"]["seq"] = state["seq"] + 1
    if fault == "weak":
        rows[1]["confidence"] = 0.5
    if fault == "missing":
        rows[1].pop("confidence")
    if fault == "duplicate":
        rows[1]["text"] = rows[0]["text"]
    if fault == "overlap":
        rows[1]["box"] = rows[0]["box"]
    if fault == "one":
        rows.pop()
    assert not ReleasedText().remember(image, state, match, 5, 305)


@pytest.mark.parametrize(
    "fault",
    [
        "old_id",
        "new_id",
        "since",
        "reappeared",
        "ambiguous",
        "motion",
        "other_text",
        "glyph",
        "same_label",
        "duplicate",
        "untracked_duplicate",
        "unknown_box",
        "epoch",
        "stream",
        "baseline",
        "reset",
        "gap",
        "timeout",
        "future",
        "revision",
        "request",
        "missing",
        "changed_shape",
    ],
)
def test_discontinuity_conflict_or_ambiguity_consumes_the_opportunity(fault):
    tool = released()
    assert not tool.observe(scene(240), frame(33, 240), 5, QUERY, 3410)
    state = frame(34, 225)
    current = state["objects"][0]
    image = scene(225)
    if fault in ("old_id", "new_id"):
        current["id"] = 1 if fault == "old_id" else 11
    if fault == "since":
        current["since"] = 32
    if fault in ("ambiguous", "reappeared"):
        current["status"] = fault
    if fault == "motion":
        state, image = frame(34, 240), scene(240)
    if fault == "other_text":
        current["text"] = "Birch"
    if fault == "glyph":
        image = scene(225, second="73Q8")
    if fault in ("same_label", "duplicate", "untracked_duplicate"):
        other = frame(34, 20)["objects"][0]
        other["id"] = 21
        state["regions"].append(dict(box=rect(20)))
        if fault != "untracked_duplicate":
            state["objects"].append(other)
        image = scene(225, 20, second="XX" if fault == "same_label" else "73Q9")
    if fault == "unknown_box":
        state["regions"].clear()
    if fault == "missing":
        state["objects"].clear()
    if fault == "changed_shape":
        image = image[:, :-1]
    changes = {
        "epoch": dict(epoch=2),
        "stream": dict(stream="b"),
        "baseline": dict(phase="baseline"),
        "reset": dict(reset="resize"),
        "gap": dict(seq=35),
    }
    state.update(changes.get(fault, {}))
    now = dict(timeout=3700, future=3499).get(fault, 3510)
    assert not tool.observe(image, state, 6 if fault == "revision" else 5, "" if fault == "request" else QUERY, now)
    assert not tool.observe(scene(225), frame(34, 225), 5, QUERY, 3510)


@pytest.mark.parametrize("fault", ["repeat", "late", "first_gap", "stale_track", "old_id", "revision", "request"])
def test_first_frame_must_be_fresh_unambiguous_and_immediately_after_release(fault):
    tool = released()
    first = frame(33, 240)
    if fault == "repeat":
        first["seq"] -= 1
    if fault == "late":
        first.update(ms=3551, expires_ms=3701)
    if fault == "first_gap":
        first["seq"] += 1
    if fault == "stale_track":
        first["objects"][0]["since"] = 28
    if fault == "old_id":
        first["objects"][0]["id"] = 1
    revision = 6 if fault == "revision" else 5
    request = "Follow Birch" if fault == "request" else QUERY
    assert not tool.observe(scene(240), first, revision, request, first["ms"] + 10)
    assert not tool.observe(scene(240), frame(33, 240), 5, QUERY, 3410)
    assert not tool.observe(scene(225), frame(34, 225), 5, QUERY, 3510)


def test_no_release_or_bad_receipt_or_replayed_release_cannot_start_recovery():
    tool = ReleasedText()
    assert tool.remember(*pressed(), 5, 305)
    assert not tool.observe(scene(240), frame(33, 240), 5, QUERY, 3410)
    assert not tool.observe(scene(225), frame(34, 225), 5, QUERY, 3510)
    assert tool.remember(*pressed(), 6, 305)
    assert not tool.release(frame(32, 66), 7, QUERY, 3305)
    assert not tool.release(frame(32, 66), 6, QUERY, 3305)
    assert tool.remember(*pressed(), 7, 305)
    assert tool.release(frame(32, 66), 7, QUERY, 3305)
    assert not tool.release(frame(32, 66), 7, QUERY, 3305)
    assert not tool.observe(scene(240), frame(33, 240), 7, QUERY, 3410)
    assert not tool.observe(scene(225), frame(34, 225), 7, QUERY, 3510)
