from copy import deepcopy

import pytest

from live import inspect_events


def events():
    return [
        dict(event="field_choice", decision_id=1, sonic_ms=4, review=False),
        dict(event="sent", decision_id=1),
        dict(event="sent", decision_id=1),
        dict(event="field_choice", decision_id=2, sonic_ms=190, review=True),
        dict(event="slot_choice", decision_id=3, sonic_ms=150, review=False),
        dict(event="denied", decision_id=3, reason="speech_changed"),
        dict(event="comparison_choice", decision_id=4, sonic_ms=2),
        dict(event="sent", decision_id=4),
        dict(event="decision_preparation", counts=dict(
            prepared=2, scheduled=2, scheduled_field=2, matched_field=1, matched_busy=1, retired=1,
        )),
    ]


def test_call_latency_and_repeated_sends_are_different_counts():
    row = inspect_events(events(), True)
    assert row["preparation"]["matched_busy"] == 1
    assert row["channels"] == {
        "field": dict(calls=2, fast=1, latency_ms=[4, 190], used=1, sent=2, denied={}, reviews=1),
        "slot": dict(calls=1, fast=1, latency_ms=[150, 150], used=0, sent=0,
                     denied={"speech_changed": 1}, reviews=0),
    }


@pytest.mark.parametrize("i", [-1, 0])
def test_multiple_summaries_and_duplicate_choice_ids_are_rejected(i):
    rows = events()
    rows.append(deepcopy(rows[i]))
    with pytest.raises(ValueError):
        inspect_events(rows, True)


def test_preparation_summary_must_agree_with_manifest_and_counts():
    rows = events()
    assert inspect_events(rows[:-1], False)["preparation"] is None
    for enable in (False, True):
        with pytest.raises(ValueError):
            inspect_events(rows if not enable else rows[:-1], enable)
    rows[-1]["counts"]["matched_ready"] = 2
    with pytest.raises(ValueError):
        inspect_events(rows, True)
