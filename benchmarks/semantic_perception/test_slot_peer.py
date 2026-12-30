"""Synthetic reference patches, direct matching and conservative failure paths."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

if __package__:
    from . import slot_peer
    from .slot_history import Callouts
    from .test_symbol_memory import scene
else:
    import slot_peer
    from slot_history import Callouts
    from test_symbol_memory import scene


def _frame(n, *symbols):
    image, boxes = scene(*symbols)
    return SimpleNamespace(image=image, stream="A", epoch=1, seq=n, ms=120 * n), boxes


def _history(fault):
    history = Callouts()
    for n in range(1, 7):
        if (fault == "duplicate" and n == 2) or (fault == "single" and n == 6):
            continue
        subject = ("bar", "stem", "ring")[(n - 1) // 2]
        reference = "ring" if n in (3, 4) else "stem"
        if fault == "unknown" and n >= 5:
            reference = "bar"
        sample, boxes = _frame(n, (95, 85, 41, subject), (247, 130, 24, reference))
        row = dict(kind="request", subject=boxes[0], relation=dict(op="after", other=boxes[1], steps=None))
        if fault == "change" and n >= 5:
            row["kind"] = "change"
        audio = 5 if fault == "audio_gap" and n >= 4 else 4
        assert history.add(sample, [row] * (2 if fault == "duplicate" and n == 1 else 1), audio=audio)
        sample.image[:] = 0
    return history


def _bind(history, fault="", seq=8):
    sample, members = _frame(seq, (70, 120, 35, "ring"), (215, 121, 35, "bar"), (331, 120, 35, "stem"))
    audio = 4
    if fault in ("audio_gap", "audio_after"):
        audio = 5
    elif fault == "no_audio":
        audio = None
    elif fault == "epoch":
        sample.epoch += 1
    elif fault == "resume":
        sample.epoch += 1
        assert history.resume(("A", 1), ("A", 2))
    elif fault == "stream":
        sample.stream = "B"
    elif fault == "stale":
        sample.ms += history.lifetime
    elif fault == "duplicate_current":
        image, extra = scene((453, 121, 35, "stem"))
        sample.image[:, 398:] = image[:, 398:]
        members.extend(extra)
    grid = dict(member_status="observed", members=members)
    real = history.icons.match

    def observed(*args, **kwargs):
        result = real(*args, **kwargs)
        for item in result["matches"]:
            source = item["source"]
            n, reference = source["seq"], source["box"][0] > 150
            if n >= 5 and reference or fault == "only_one_anchor" and n == 2 and reference:
                item.update(status="ambiguous" if fault == "ambiguous" else "weak", box=None)
            if fault == "bad_subject" and n >= 5 and not reference:
                item.update(status="weak", box=None)
            if fault == "contradiction" and n == 2 and reference:
                item.update(status="matched", box=members[0])
            if fault == "future" and n == 2 and reference:
                source["seq"] = sample.seq + 1
            if fault == "other_period" and n == 2 and reference:
                source["epoch"] = sample.epoch - 1
        return result

    with patch.object(history.icons, "match", observed):
        return history.bind(sample, grid, dict(status="observed"), audio=audio)


def test_weak_references_must_have_their_own_independent_witnesses_and_current_match():
    history = _history("")
    before = [row.content["relation"]["other"] for row in history.rows]
    found = _bind(history)
    assert found["status"] == "observed"
    assert sorted((r["uid"], r["relation"]["other"]) for r in found["records"]) == [(0, 2), (1, 2), (2, 0)]
    assert before == [row.content["relation"]["other"] for row in history.rows]
    assert not _bind(history, "only_one_anchor", 9)["records"]


@pytest.mark.parametrize("fault", [
    "unknown", "duplicate", "single", "only_one_anchor", "contradiction", "ambiguous", "bad_subject",
    "future", "other_period", "change", "stream", "epoch", "resume", "stale", "duplicate_current",
    "audio_gap", "audio_after", "no_audio",
])
def test_missing_contradictory_or_discontinuous_evidence_never_creates_a_relation(fault):
    result = _bind(_history(fault), fault)
    assert result["status"] != "observed" and not result["records"]


def test_ambiguous_independent_peak_cannot_be_hidden_by_the_joint_registration():
    assert slot_peer._winner([[0.8, 0.8, 0.9, 0.9], [0.2, 0.1, 0.3, 0.9]]) is None
    assert slot_peer._winner([[0.8, 0.8, 0.9, 0.9], [0.2, 0.1, 0.3, 0.95]]) is None


def test_expensive_registration_requires_resolved_axis_tags_and_a_bounded_gallery():
    history = _history("")
    with patch.object(slot_peer, "_compare", side_effect=AssertionError("unexpected registration")):
        with patch.object(slot_peer, "_MAX_TARGETS", 1):
            assert not _bind(history)["records"]
        history.rows[0].tag = np.zeros((40, 40, 3), dtype=np.uint8)
        with patch(Callouts.__module__ + ".TagMatcher") as tags:
            tags.return_value.return_value = None
            assert not _bind(history, seq=9)["records"]


def test_a_gap_cannot_be_reversed_by_supplying_an_older_generation():
    history = _history("")
    assert not _bind(history, "audio_after")["records"]
    assert not _bind(history, seq=9)["records"]
