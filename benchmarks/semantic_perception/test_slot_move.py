"""Only a measured, acknowledged translation may explain a local interruption."""

from types import SimpleNamespace

import numpy as np
import pytest

if __package__:
    from .test_slot_actions import _remembered_schedule, _fresh_grid
else:
    from test_slot_actions import _remembered_schedule, _fresh_grid


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "not_sent",
        "different",
        "extra",
        "missing",
        "duplicate",
        "flat",
        "oversize",
        "speech",
        "audio",
        "expired",
        "wrong_point",
        "epoch",
        "old_receipt",
        "grid",
        "pending",
    ],
)
def test_only_independently_verified_move_can_preserve_candidate_facts(fault):
    slots, frame, reading = _remembered_schedule()
    voice = SimpleNamespace(ready=True, discontinuities=0, revision=4)
    state = dict(stream=frame.stream, epoch=frame.epoch, phase="quiet", seq=12, ms=1700)
    img = np.full((400, 640, 3), 30, np.uint8)
    img[:56] = 150
    rng = np.random.default_rng(66)
    w, h = (166, 162) if fault == "oversize" else (72, 96)
    obj = rng.integers(65, 250, size=(h, w, 3), dtype=np.uint8)
    if fault == "flat":
        obj[:] = 210
    src, dst = (70, 150, 70 + w, 150 + h), (380, 95, 380 + w, 95 + h)
    img[150 : 150 + h, 70 : 70 + w] = obj
    changed = img.copy()
    if fault != "missing":
        changed[95 : 95 + h, 380 : 380 + w] = obj if fault != "different" else obj[::-1]
    if fault != "duplicate":
        changed[150 : 150 + h, 70 : 70 + w] = 30
    if fault == "extra":
        changed[235:352, 200:330] = 245
    assert slots.observe(img, state, voice) is None
    points = [[x + w // 2, y + h // 2] for x, y, _, _ in (src, dst)]
    if fault == "wrong_point":
        points.reverse()
    if fault != "not_sent":
        slots.moved(dict(op="drag", signature=(src, dst), points=points), state, voice)
    if fault == "old_receipt":
        state = dict(state, seq=13, ms=1800)
        assert slots.observe(img, state, voice) is None
    if fault == "speech":
        voice.revision += 1
    if fault == "audio":
        voice.discontinuities += 1
    if fault == "grid":
        slots.seen_grid = True
    if fault == "pending":
        slots.revision = SimpleNamespace(pending=True)
    later = dict(
        state,
        seq=state["seq"] + 1,
        reset="time_gap",
        phase="baseline",
        ms=state["ms"] + (401 if fault == "expired" else 280),
        epoch=frame.epoch + (2 if fault == "epoch" else 1),
    )
    assert slots.observe(changed, later, voice) is None
    assert not slots.session and not slots.previous
    assert bool(slots.history.rows) == (fault == "none")
    if fault == "none":
        slots.ingest(_fresh_grid(frame, 15, later), reading)
        assert not slots.session
        slots.ingest(_fresh_grid(frame, 16, later), reading)
        assert slots.session and not slots.session.pending and not slots.session.done
