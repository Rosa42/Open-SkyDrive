"""Synthetic controller tests. A forecast measures motion but grants no action."""

from copy import deepcopy
from types import SimpleNamespace
import json

import pytest

if __package__:
    from .contact_action import Contacts
else:
    from contact_action import Contacts


def frame(seq=0, ms=1000, *, prediction=True, first=False):
    target = dict(id=61, text="token_private", source="outline", box=[30, 15, 60, 25])
    track = dict(id=817, box=[0, 16, 10, 24], velocity=[100, 0])
    forecast = dict(
        kind="approaching",
        track_id=817,
        target_id=61,
        text=target["text"],
        ms=ms,
        target_box=target["box"].copy(),
        box=track["box"].copy(),
        velocity=[100, 0],
        window_ms=[ms + 170, ms + 230],
    )
    return dict(
        seq=seq,
        ms=ms,
        epoch=2,
        stream="private_source",
        reset=None,
        targets=[target],
        tracks=[track],
        predictions=[forecast] if prediction else [],
        events=[forecast] if first else [],
    )


def next_frame(ms=1100):
    data = frame(1, ms, prediction=False)
    data["tracks"][0]["box"] = [10, 16, 20, 24]
    return data


def observer(*, review=False):
    logs = []
    c = Contacts(
        dict(selection="respond", review=review),
        lambda **kw: logs.append(kw),
        "Press the matching digit when the marker reaches the control.",
    )
    return c, logs


def step(c, data, delay=20, *, objects=(), expiry=100):
    state = {key: data[key] for key in ("seq", "ms", "epoch", "stream", "reset")}
    state.update(expires_ms=data["ms"] + expiry, objects=objects)
    before = deepcopy(data), deepcopy(state)
    calls = []

    def feed(image, state):
        calls.append("feed")
        return data

    def clock():
        calls.append("clock")
        return state["ms"] + delay

    c.stream = SimpleNamespace(feed=feed)
    result = c.propose(None, state, clock)
    assert calls == (["feed", "clock"] if c.enabled else [])
    assert before == (data, state)
    return result


def finish(c, logs):
    c.flush()
    n = len(logs)
    c.flush()
    assert len(logs) == n
    (report,) = [row for row in logs if row["event"] == "contact_forecast"]
    assert report["predictions"] == report["usable"] + sum(report["rejected"].values())
    assert report["usable"] == report["checked"] + sum(report["next_rejected"].values())
    line = json.dumps(report, allow_nan=False)
    assert not any(
        k in line for k in ("token_private", "private_source", "track_id", "target_id", "velocity", "seq", "box")
    )
    return report


def test_refresh_on_empty_events_same_feed_measured_at_delivery_and_no_tail_loss():
    c, logs = observer()
    assert step(c, frame(first=True), 15) is None
    update = next_frame()
    update["predictions"] = frame(1, 1100)["predictions"]
    update["predictions"][0].update(box=[10, 16, 20, 24], velocity=[120, 0], window_ms=[1170, 1230])
    update["tracks"][0]["velocity"] = [120, 0]
    assert step(c, update, 55) is None
    final = next_frame(1200)
    final["seq"] = 2
    final["tracks"][0]["box"] = [22, 16, 32, 24]
    assert step(c, final, 30) is None
    assert not c.sent
    report = finish(c, logs)
    assert (report["frames"], report["prediction_frames"], report["empty_event_frames"]) == (3, 2, 1)
    assert (report["predictions"], report["transitions"], report["usable"], report["checked"]) == (2, 1, 2, 2)
    assert (report["within3"], report["hold3"], report["transition3"]) == (2, 0, 1)
    assert report["age_ms"]["p95"] == 55 and report["lead_ms"]["p50"] == 15
    assert report["width_ms"]["p95"] == 60
    assert report["mean_error_px"] == 0 and report["mean_hold_px"] == 11
    batches = [row["counts"] for row in logs if row["event"] == "contact_counts"]
    assert batches == [dict(unconfirmed=1, no_transition=2)]


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("expired", "expired"),
        ("backwards", "clock"),
        ("late", "late_window"),
        ("dup_label", "identity"),
        ("dup_id", "identity"),
        ("moved", "outline"),
        ("no_outline", "outline"),
        ("missing", "track"),
        ("wrong", "track"),
        ("ambiguous", "track"),
        ("invalid", "invalid"),
        ("duplicate", "duplicate"),
        ("overload", "overflow"),
    ],
)
def test_do_not_forecast_on_expiry_ambiguity_disagreement_or_malformed_window(fault, reason):
    c, logs = observer()
    data = frame()
    label = data["targets"][0]
    track = data["tracks"][0]
    if fault == "late":
        data["predictions"][0]["window_ms"][0] = 1020
    if fault == "dup_label":
        data["targets"].append(dict(label, id=56, text=label["text"].upper()))
    if fault == "dup_id":
        data["targets"].append(dict(label, text="other"))
    if fault == "moved":
        label["box"][0] += 1
    if fault == "no_outline":
        label["source"] = "text"
    if fault == "missing":
        data["tracks"].clear()
    if fault == "wrong":
        track["box"][0] += 1
    if fault == "ambiguous":
        data["tracks"].append(dict(track))
    if fault == "invalid":
        data["predictions"][0]["window_ms"].reverse()
    if fault == "duplicate":
        data["predictions"] *= 2
    if fault == "overload":
        data["predictions"] *= 200
    assert step(c, data, {"expired": 101, "backwards": -1}.get(fault, 20)) is None
    result = finish(c, logs)
    assert result["rejected"] == {reason: len(data["predictions"])}


@pytest.mark.parametrize(
    "fault,reason",
    [
        ("lost", "track"),
        ("replaced", "identity"),
        ("ambiguous", "identity"),
        ("moved", "outline"),
        ("source", "break"),
        ("epoch", "break"),
        ("reset", "reset"),
        ("skipped", "break"),
        ("regress", "clock"),
        ("before", "before_read"),
        ("expired", "expired"),
        ("late", "late_delivery"),
        ("end", "censored"),
        ("after", "outside_window"),
    ],
)
def test_only_the_immediate_successor_can_check_a_forecast(fault, reason):
    c, logs = observer()
    a = frame()
    if fault == "after":
        a["predictions"][0]["window_ms"] = [1060, 1095]
    assert step(c, a) is None
    if fault != "end":
        data = next_frame(dict(regress=999, before=1010).get(fault, 1100))
        target = data["targets"][0]
        if fault == "lost":
            data["tracks"].clear()
        if fault == "replaced":
            target["text"] = "other"
        if fault == "ambiguous":
            data["targets"].append(dict(target, id=111))
        if fault == "moved":
            target["box"][0] += 1
        if fault == "source":
            data["stream"] = "foreign"
        if fault == "epoch":
            data["epoch"] += 1
        if fault == "reset":
            data["reset"] = "scene_change"
        if fault == "skipped":
            data["seq"] += 1
        assert step(c, data, {"expired": 101, "late": 81}.get(fault, 20)) is None
        assert not c.forecast.pending
    report = finish(c, logs)
    assert report["next_rejected"] == {reason: 1} and not report["checked"]


def test_forecasts_do_not_authorize_arrival_or_override_veto_and_do_not_suppress_real_hit():
    for mode in ("turn_back", "veto", "expired", "actual"):
        c, logs = observer()
        assert step(c, frame()) is None
        b = next_frame()
        if mode == "turn_back":
            b["tracks"][0]["box"] = [-1, 16, 9, 24]
        else:
            b["targets"][0]["text"] = "9"
            b["events"] = [
                dict(
                    kind="arrived",
                    confidence=0.82,
                    overlap=0.3,
                    text="9",
                    target_id=61,
                    track_id=817,
                    target_box=b["targets"][0]["box"],
                )
            ]
        stop = dict(text="Pause", status="observed", evidence=dict(text=dict(seq=1, ms=1100)))
        hit = step(c, b, 101 if mode == "expired" else 20, objects=[stop] if mode == "veto" else [])
        if mode == "actual":
            assert hit == dict(identity=(2, 817), value="9", box=b["targets"][0]["box"])
        else:
            assert hit is None
        report = finish(c, logs)
        if mode == "turn_back":
            assert report["checked"] == 1 and report["within3"] == 0 and report["mean_error_px"] == 11
    c, logs = observer(review=True)
    assert step(c, frame()) is None
    c.flush()
    assert logs == []


@pytest.mark.parametrize("fault", ["missing", "unset", "bad_shape", "absent_id", "null", "wrong_id", "bad_coord"])
def test_malformed_side_packet_never_breaks_a_real_arrival(fault):
    c, logs = observer()
    data = frame()
    bad = data["predictions"][0]
    if fault == "missing":
        del bad["box"]
    if fault == "unset":
        bad["window_ms"] = None
    if fault == "bad_shape":
        bad["box"] = []
    if fault == "absent_id":
        del bad["track_id"]
    if fault == "null":
        data["predictions"] = [None]
    if fault == "bad_coord":
        bad["box"][2] = None
    if fault == "wrong_id":
        bad["target_id"] = []
    data["targets"].append(dict(id=62, text="9", source="outline", box=[90, 15, 120, 25]))
    data["events"] = [
        dict(
            kind="arrived",
            confidence=0.82,
            overlap=0.3,
            text="9",
            target_id=62,
            track_id=818,
            target_box=data["targets"][1]["box"],
        )
    ]
    assert step(c, data) is not None
    assert finish(c, logs)["rejected"] == {"invalid": 1}


def test_study_age_budget_does_not_change_the_live_expiry():
    c, logs = observer()
    data = frame()
    data["targets"].append(dict(id=62, text="9", source="outline", box=[90, 15, 120, 25]))
    data["events"] = [
        dict(
            kind="arrived",
            confidence=0.82,
            overlap=0.3,
            text="9",
            target_id=62,
            track_id=818,
            target_box=data["targets"][1]["box"],
        )
    ]
    assert step(c, data, 110, expiry=150) is not None
    assert finish(c, logs)["rejected"] == {"past_budget": 1}


def test_flush_preserves_batch_boundaries_and_does_not_drop_the_tail():
    c, logs = observer()
    for seq in range(257):
        assert step(c, frame(seq, 1000 + seq * 100, prediction=False)) is None
    assert len(logs) == 1
    report = finish(c, logs)
    assert [sum(q["counts"].values()) for q in logs if q["event"] == "contact_counts"] == [256, 1]
    assert not report["predictions"] and report["frames"] == 257
    assert report["mean_error_px"] is None


def test_broken_forecast_is_isolated_and_cannot_take_authority(monkeypatch):
    c, logs = observer()
    data = frame()
    data["targets"].append(dict(id=62, text="9", source="outline", box=[90, 15, 120, 25]))
    data["events"] = [
        dict(
            kind="arrived",
            confidence=0.82,
            overlap=0.3,
            text="9",
            target_id=62,
            track_id=818,
            target_box=data["targets"][1]["box"],
        )
    ]

    def broken(*args):
        raise RuntimeError("diagnostic only")

    monkeypatch.setattr(c.forecast, "observe", broken)
    assert step(c, data)["value"] == "9"
    assert step(c, frame()) is None
    c.flush()
    assert sum(e["event"] == "contact_forecast_fault" for e in logs) == 1
    assert not any(e["event"] == "contact_forecast" for e in logs)
