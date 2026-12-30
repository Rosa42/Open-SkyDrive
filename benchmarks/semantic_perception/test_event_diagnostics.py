"""No recorded media, model, deadline scheduling or game fixtures."""

import json
from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

from freefall.perception import event_examples

if __package__:
    from . import event_binding, event_diagnostics
else:
    import event_binding
    import event_diagnostics


def test_owner_counts_read_only_once_per_motion(monkeypatch):
    bank = event_examples.EventExamples()
    image = np.zeros((50, 100, 3), np.uint8)
    before = image.copy()
    calls = []
    original = event_examples._owner

    def owner(box, anchors):
        calls.append(box)
        return original(box, anchors)

    monkeypatch.setattr(event_examples, "_owner", owner)
    boxes = [[5, 0, 10, 4], [7, 7, 12, 11], [4, 14, 9, 18], [6, 20, 11, 24], [48, 1, 52, 6], [93, 2, 96, 7]]
    motions = [(12, b, np.ones(3, dtype=np.float32)) for b in boxes]
    monkeypatch.setattr(event_examples, "_motions", lambda *a: (motions, [0, 0]))
    active = {13: [0, 25, 4, 30], 14: [96, 25, 100, 30]}
    bank.update(image, ms=20, epoch=1, seq=1, active=())
    result = bank.update(image, ms=55, epoch=1, seq=2, active=active)
    assert calls == boxes
    assert bank.assignment == {"components": 6, "unassigned": 1, "overflow": 1, "kept": {13: 3, 14: 1}}
    assert result[13]["evidence"]["boxes"] == boxes[:3]
    assert result[14]["evidence"]["boxes"] == boxes[-1:]
    assert all(set(result[k]) == {"label", "id", "score", "evidence"} for k in result)
    assert np.array_equal(before, image)
    bank.update(image, ms=80, epoch=1, seq=3, active=())
    assert bank.assignment is None
    bank.reset()
    assert bank.assignment is None


def state(seq, epoch=1):
    return dict(seq=seq, epoch=epoch, stream="private", ms=seq * 80, expires_ms=seq * 80 + 150, objects=[])


def cue(k, phase="trigger"):
    return dict(
        phase=phase,
        id=k,
        event="continued",
        anchor=[1, 2, 9, 11],
        first_ms=0,
        preparation_id=37,
        phrase="private prompt",
        evidence={"source": "ocr"},
    )


def vote(reason, label=None, support=1, score=0.8):
    return dict(
        id=11,
        label=label,
        score=score,
        evidence=dict(
            reason=reason,
            steps=2,
            support=support,
            runner_up=0.72,
            example_id=314,
            boxes=[[24, 25, 31, 32]],
            last_motion_seq=2,
            scroll=[0, 0],
        ),
    )


def record(seq, reason="weak", *, epoch=1, delay=120, candidate=False, concurrent=False, support=1):
    obs = state(seq, epoch)
    signals = [cue(11)] + ([cue(18)] if concurrent else [])
    hit = vote(reason, "private name" if candidate else None, support)
    rows = {11: hit}
    if concurrent:
        rows[18] = dict(evidence=dict(reason="insufficient_motion", steps=1))
    offers = [dict(id=11, key="private", label="private name", proof=hit)] if candidate else []
    assignment = {"components": 2, "unassigned": int(concurrent), "overflow": 0, "kept": {11: 1, 18: 0}}
    return event_diagnostics.measure(
        obs, signals, rows, assignment, (), {}, offers, set(), obs["ms"] + delay if delay is not None else None
    )


def test_mutually_exclusive_event_stages_and_unrounded_deadline():
    rows = [
        record(2, "insufficient_motion", concurrent=True),
        record(3),
        record(4, "matched", candidate=True, delay=150.00001),
        record(5, "matched", candidate=True, delay=151),
        record(6, "matched", candidate=True, epoch=2, delay=150),
        record(7, "stale_motion", epoch=2),
    ]
    before = deepcopy(rows)
    report = event_diagnostics.summarize(rows)
    assert rows == before
    assert report["frames"] == 6 and report["observations"] == 7 and report["triggers"] == 3
    assert report["concurrent"] == 2
    assert report["best"] == {"candidate": 2, "insufficient_motion": 1}
    assert report["best_in_time"] == {"candidate": 1, "weak": 1, "insufficient_motion": 1}
    assert report["frame_reasons"] == {"matched": 3, "insufficient_motion": 2, "weak": 1, "stale_motion": 1}
    first, second, third = report["events"]
    assert first["first_candidate"] == 4 and first["first_timely_candidate"] is None
    assert second["first_candidate"] is None and second["count"] == 1
    assert third["first_timely_candidate"] == 6 and third["count"] == 2
    assert first["peak_support"] == 1
    assert first["first_seq"] == 2 and first["last_seq"] == 5
    assert "private" not in json.dumps((rows, report), allow_nan=False)


def test_missing_clock_and_missing_visual_evidence_are_not_a_match():
    report = event_diagnostics.summarize([record(3, "matched", delay=None, candidate=True), record(4, delay=-4)])
    assert report["best"] == {"candidate": 1}
    assert report["best_in_time"] == {"unknown_clock": 1}
    assert event_diagnostics.measure(state(2), [cue(73, "preparation")], {}, None, None, {}, [], set(), None) is None
    row = event_diagnostics.measure(state(2), [cue(73)], {}, None, None, {}, [], set(), None)
    assert row["items"][0]["reason"] == "unobserved"
    assert row["items"][0]["owned"] is None


@pytest.mark.parametrize("fault", ["duplicate", "disordered", "same_id", "missing_id", "dropped_tick"])
def test_bad_observations_never_inflate_the_denominator(fault):
    rows = [record(3), record(4)]
    if fault == "duplicate":
        rows.append(record(4))
    if fault == "disordered":
        rows.reverse()
    if fault == "same_id":
        rows[0]["items"].append(deepcopy(rows[0]["items"][0]))
    if fault == "missing_id":
        del rows[1]["items"][0]["id"]
    if fault == "dropped_tick":
        rows[1] = record(5)
    with pytest.raises(ValueError):
        event_diagnostics.summarize(rows)


@pytest.mark.parametrize(
    "reason,region,label,issued,expected",
    [
        ("weak", False, None, False, "weak"),
        ("ambiguous", True, None, False, "ambiguous"),
        ("matched", False, "private name", False, "candidate"),
        ("matched", False, "absent", False, "missing_control"),
        ("matched", True, "absent", False, "disagreement"),
        ("matched", False, "private name", True, "issued"),
        ("weak", True, None, False, "candidate"),
        ("no_examples", True, None, False, "no_examples"),
    ],
)
def test_log_does_not_change_binding_or_expose_visual_content(monkeypatch, reason, region, label, issued, expected):
    image = np.zeros((50, 100, 3), np.uint8)
    original = image.copy()
    obs = state(2)
    logs = []
    binding = event_binding.EventBinding(
        dict(preparation="preview", trigger="act", allowed={}), lambda **row: logs.append(row)
    )
    binding.signals = SimpleNamespace(update=lambda *_: [cue(11)] if _[1]["seq"] == 2 else [])
    main = vote(reason, label)
    local = {"label": "private name", "score": 0.91, "evidence": {"private": 42}}
    binding.bank = SimpleNamespace(update=lambda *a, **kw: {11: main} if kw["active"] else {})
    binding.regional = SimpleNamespace(update=lambda *a, **kw: {11: local} if region else {})
    monkeypatch.setattr(event_binding, "legend", lambda *a: {"private name": ("x", [12, 13, 17, 18])})
    monkeypatch.setattr(event_binding, "_verified_group", lambda *a: ("verified",))
    monkeypatch.setattr(event_binding, "perf_counter", lambda: 0.300)
    binding.observe(image, state(1))
    if issued:
        binding.issued.add(11)
    options = binding.observe(image, obs)
    assert obs == state(2) and np.array_equal(original, image)
    if expected == "candidate":
        assert options == [
            dict(id=11, key="x", label="private name", proof=main if label else dict(local, method="region_motion"))
        ]
    else:
        assert not options
    reports = [x for x in logs if x["event"] == "event_observation"]
    assert len(reports) == 1 and reports[0]["timely"]
    row = reports[0]["items"][0]
    assert row["stage"] == expected and row["reason"] == reason
    assert row["region_vote"] == region and row["has_preparation"]
    assert "private" not in json.dumps(reports, allow_nan=False)
    main["evidence"]["support"] = 99
    assert row["support"] == 1


def test_retrieval_is_reported_independently_of_control_and_execution():
    row = record(1, "matched", delay=162, candidate=True)
    row["items"][0]["stage"] = "missing_control"
    rows = [row, record(2, "weak"), record(3, "matched", candidate=True)]
    report = event_diagnostics.summarize(rows)
    assert report["best_retrieval"] == {"matched": 1}
    assert report["best"] == {"candidate": 1}
    item = report["events"][0]
    assert item["first_match"] == 1 and item["first_timely_match"] == 3
    assert item["first_candidate"] == 3 and item["first_timely_candidate"] == 3


def test_actual_visible_id_is_never_a_label_source_on_the_wire():
    # Verify that neither an untrusted diagnostic string nor unrecognized reason leaks.
    row = cue(7)
    hit = vote("private label")
    observed = event_diagnostics.measure(state(3), [row], {7: hit}, None, None, {}, [], set(), 269)
    assert "private" not in json.dumps(observed)
    assert observed["items"][0]["reason"] == "unobserved"


def test_observer_exception_does_not_suppress_or_create_a_candidate(monkeypatch):
    im = np.zeros((50, 100, 3), np.uint8)
    logs = []
    binding = event_binding.EventBinding(
        dict(preparation="preview", trigger="act", allowed={}), lambda **r: logs.append(r)
    )
    binding.signals = SimpleNamespace(update=lambda *_: [cue(11)])
    binding.bank = SimpleNamespace(update=lambda *a, **kw: {11: vote("matched", "x")})
    binding.regional = SimpleNamespace(update=lambda *a, **kw: {})
    monkeypatch.setattr(event_binding, "legend", lambda *a: {"x": ("s", [12, 13, 17, 18])})

    def broken(*args):
        raise RuntimeError("diagnostic only")

    monkeypatch.setattr(event_binding.event_diagnostics, "measure", broken)
    assert binding.observe(im, state(1))[0]["key"] == "s"
    binding.issued.add(11)
    assert not binding.observe(im, state(2))
    assert sum(e["event"] == "event_observation_fault" for e in logs) == 1
