"""No model, visual evidence, commands or venue secrets required."""

import pytest

from lifecycle_audit import clocks, progress


def test_timing_requires_matching_child_and_later_response():
    product = {"actions": [{"seq": 5, "elapsed_ms": 100, "pressed": True, "error": False, "verdict": "allow"}]}
    row = dict(
        type="timing",
        frame_t=1,
        request_t=1.05,
        dispatched_t=1.1,
        app_response_t=1.2,
        extra=dict(risk_ms=0.2, app_frame_seq=6, bound_seq=5),
    )
    out = clocks(product, [row])
    assert out["observed_changes"] == 1
    assert out["frame_to_return_ms"]["p95"] == 100
    assert out["return_to_change_ms"]["median"] == 100
    # The parent's final child metadata never counts as a second action.
    parent = dict(row, command='point "example"')
    assert clocks(product, [parent, row]) == out
    row["extra"]["app_frame_seq"] = 5
    with pytest.raises(ValueError):
        clocks(product, [row])
    row["extra"]["bound_seq"] = 4
    row["extra"]["app_frame_seq"] = 6
    with pytest.raises(ValueError):
        clocks(product, [row])
    with pytest.raises(ValueError):
        clocks(product, [])


def test_missing_exit_data_is_unknown_and_out_of_scope_values_do_not_escape():
    tx = dict(enter_seq=5, read_seq=7, revision=3)
    product = dict(transactions=[tx], counts={})
    result = dict(
        rounds=[
            dict(
                level=1,
                events=[dict(type="voice", ms=100), dict(type="desk-write", ms=400), dict(type="desk-score", ms=1200)],
            )
        ]
    )
    row = progress(product, result)
    assert row["exits"] is None
    assert row["rounds"][0]["last_write_to_score_ms"] == 800
    product["field_exits"] = [dict(seq=6, revision=3, reason="frame_reset", grid=None, private="value")]
    row = progress(product, result)
    assert "private" not in repr(row) and not row["exits"][0]["read_before_exit"]
    assert row["exits"][0]["previous_read_seq"] == 7
    product["field_exits"][0]["reason"] = "private"
    with pytest.raises(ValueError):
        progress(product, result)
    product["transactions"] = []
    with pytest.raises(ValueError):
        progress(product, result)
