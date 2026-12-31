"""An episode ending is distinct from a count of frames without a proposal."""

import json
from collections import Counter
from types import SimpleNamespace

import pytest

from freefall.point.sheet import SheetObserver


@pytest.fixture
def sheet():
    report = SimpleNamespace(counts=Counter())
    obs = SheetObserver("private", {}, lambda *_: None, None, None, report, lambda: 2000)
    form = obs.form
    form.fingerprint = (("private row",), ("private column",))
    form.targets = {("private row", "private column"): ("copy", "private value")}
    form.sent = {"private token"}
    form.last_grid = 1000
    form.requests = 1
    obs.after_write = 1750
    try:
        yield obs
    finally:
        obs.close()


def sample(ms=2000):
    return dict(ms=ms, seq=15, objects=[], phase="current", reset=False)


def test_retire_once_without_retaining_headers_tokens_or_values(sheet):
    grid = dict(reason="competing_grids", ambiguous=True, cells=["private cell"])
    form = sheet.form
    form._missing(None, sample(1900), sheet.speech, grid=grid)
    assert not sheet.report.field_exits and form.targets
    form._missing(None, sample(), sheet.speech, grid=grid)
    form._missing(None, sample(3000), sheet.speech, grid=grid)
    (row,) = sheet.report.field_exits
    assert row["reason"] == "missing_fields" and row["grid"] == "competing_grids"
    assert row["seq"] == 15 and row["revision"] == sheet.speech.revision
    assert row["grid_age_ms"] == 1000 and row["since_enter_ms"] == 250
    assert row["targets"] == row["sent"] == row["unsettled"] == 1
    assert not row["verified_sent"] and "private" not in json.dumps(row)
    assert form.interrupted and not form.targets and not form.sent


@pytest.mark.parametrize("cause", ["speech_gap", "frame_reset", "signature_change"])
def test_expiry_vs_invalidation(sheet, cause):
    form = sheet.form
    form.verified.update(form.sent)
    state = sample()
    if cause == "speech_gap":
        form.audio_generation = 0
        sheet.speech.update([{"kind": "gap"}])
    elif cause == "frame_reset":
        state["reset"] = "time_gap"
    else:
        form._measure = lambda *_args, **_kwargs: dict(
            reason="observed",
            ambiguous=False,
            header_cols=[0],
            header_rows=[0],
            cells=[dict(header=False, row_label="other", column_label="other", ambiguous=False)],
            box=(0, 0, 10, 10),
        )
    form.observe(None, state, sheet.speech, None)
    (row,) = sheet.report.field_exits
    assert row["reason"] == cause
    assert row["verified_sent"] == 1 and not row["unsettled"]
    assert not form.targets and form.interrupted


def test_inactive_expiry_is_not_counted_as_lost_work(sheet):
    form = sheet.form
    form.targets.clear()
    form.requests = 0
    form.sent.clear()
    form._missing(None, sample(), sheet.speech)
    assert sheet.report.field_exits == [] and not form.fingerprint


def test_only_enumerated_grid_statuses_can_be_logged(sheet):
    sheet.form._missing(None, sample(), sheet.speech, grid={"reason": "private grid"})
    assert sheet.report.field_exits[0]["grid"] == "other"
