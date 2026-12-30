import pytest
from windows import windows


def sample():
    return [
        dict(event="proposed", t=100, proposal_id=1, seq=5, op="type"),
        dict(event="sent", t=302, proposal_id=1, seq=5, dispatch_ms=1101, ms=299, op="type"),
        dict(event="frame", t=303, ms=1050, seq=5, epoch=1),
        dict(event="frame", t=325, ms=1310, seq=6, epoch=2),
    ]


def test_log_clock_bounds_not_adding_entire_processing_span():
    row, = windows(sample())
    assert row["dispatch"] == 51
    assert row["receipt_low"] < 252 < row["receipt_high"] < 254
    assert row["gap"] and row["next"] == 260


@pytest.mark.parametrize("fault", ["duplicate", "missing", "sequence", "clocks", "age"])
def test_reject_unbound_clock_and_missing_frame(fault):
    rows = sample()
    if fault == "duplicate":
        rows.append(rows[-1])
    if fault == "missing":
        rows.pop()
    if fault == "sequence":
        rows[1]["seq"] = 0
    if fault == "clocks":
        rows[-1]["t"] = 24
    if fault == "age":
        rows[2]["ms"] = 1105
    with pytest.raises(ValueError):
        windows(rows)
