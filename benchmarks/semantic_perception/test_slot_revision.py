"""A conflicting OCR result must not vote or silently erase a revision."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

if __package__:
    from . import slot_actions, slot_evidence
else:
    import slot_actions
    import slot_evidence


def collect(seq, mode="clean"):
    image = np.random.default_rng(72).integers(0, 256, (90, 248, 3), dtype=np.uint8)
    frame = SimpleNamespace(image=image, stream="test", epoch=3, seq=seq, ms=seq * 380)
    parts = [
        dict(kind="text", text="Move", box=(6, 18, 68, 68)),
        dict(kind="symbol", box=(76, 18, 126, 68)),
        dict(kind="text", text="to", box=(132, 24, 166, 60)),
        dict(kind="tag", box=(173, 18, 232, 68)),
    ]
    if mode == "letter":
        parts[-1] = dict(kind="text", text="X", box=(172, 21, 220, 57))
    if mode in ("dash", "foreign", "ink"):
        left = 156 if mode == "foreign" else 193
        parts.append(dict(kind="text", box=(left, 26, left + 16, 44), text="-", stroke=dict(scope="fragment")))
    if mode in ("ink", "new"):
        image[33:37, 194:209] = 0
    if mode == "switch":
        image[25:45, 80:111] = 150
    if mode == "insert":
        image[20:58, 168:170] = 0
    if mode == "reverse":
        parts[2]["text"] = "from"
    if mode == "stream":
        frame.stream = "another"
    clause = dict(kind="banner", box=(1, 4, 244, 84), fragments=parts)
    with patch.object(slot_evidence, "observe_clauses", return_value=dict(clauses=[clause])):
        return frame, slot_actions.read(frame, [], False)


def fresh():
    slots = slot_actions.Slots({"confirm": False}, lambda **kw: None)
    slots.ingest(*collect(1), audio=0)
    assert len(slots.history.rows) == 1
    return slots


@pytest.mark.parametrize("mode", ["letter", "dash"])
def test_only_the_two_unobscured_revision_samples_count(mode):
    slots = fresh()
    slots.ingest(*collect(2, mode), audio=0)
    assert slots.status == "checking_revision" and not slots.session
    slots.ingest(*collect(3), audio=0)
    assert [r.sequence for r in slots.history.rows] == [1, 3]
    assert not slots.history.fault and not slots.session


@pytest.mark.parametrize(
    "mode", ["ink", "foreign", "new", "switch", "insert", "stream", "reverse", "late", "audio", "again"]
)
def test_any_conflicting_edit_or_missing_corroboration_remains_unresolved(mode):
    slots = fresh()
    slots.ingest(*collect(2, mode if mode in ("ink", "foreign") else "dash"), audio=0)
    slots.ingest(
        *collect(8 if mode == "late" else 3, "letter" if mode == "again" else mode), audio=int(mode == "audio")
    )
    assert slots.history.fault == "unresolved_revision"
    assert not slots.session and not slots.history.rows


def test_grid_or_missing_observation_cannot_resolve_a_conflict():
    slots = fresh()
    slots.ingest(*collect(2, "dash"), audio=0)
    frame, _ = collect(3)
    slots.ingest(frame, dict(clauses=[]), audio=0)
    assert slots.history.fault == "unresolved_revision" and not slots.session
