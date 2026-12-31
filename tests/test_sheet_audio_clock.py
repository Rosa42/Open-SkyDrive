"""Table edits use one monotonic millisecond clock for ASR and capture evidence."""

import asyncio
from collections import Counter
from types import SimpleNamespace
from unittest.mock import Mock

import pytest
from PIL import Image

from freefall.capture.gate import encode_jpeg
from freefall.commands import parse_line
from freefall.point.bound import BoundType
from freefall.point.sheet import FieldPointer, SheetObserver, Ticket, wait_reason
from freefall.safety.gate import Verdict
from freefall.types import Frame


def final(**updates):
    packet = dict(
        kind="final",
        utterance_id=1,
        revision=1,
        text="Change the length to thirty.",
        t0_ms=1400,
        end_ms=1900,
        published_ms=1950,
    )
    packet.update(updates)
    return packet


@pytest.fixture
def observer():
    pytest.importorskip("cv2")
    pytest.importorskip("numpy")
    clock = Mock(return_value=2000)
    obs = SheetObserver(
        "Select a cell, type a number and press Enter.",
        {},
        lambda *_: None,
        None,
        None,
        SimpleNamespace(counts=Counter()),
        clock,
    )
    try:
        yield obs, clock
    finally:
        obs.close()


def feed(obs, ms, events, *, editing=True):
    display = SimpleNamespace(display_id=1, x=0, y=0, width_pt=160, height_pt=100, scale=1)
    jpeg = encode_jpeg(Image.new("RGB", (160, 100), "white"), 95)
    frame = Frame(jpeg, 160, 100, ms / 1000, obs.seq + 1, display)
    return obs.observe(frame, ms, events, editing)


@pytest.mark.parametrize("lag", [0, 100, 1000])
@pytest.mark.parametrize("published", [True, False])
@pytest.mark.parametrize("endpoint,window", [(False, 2100), (True, 4000)])
def test_quiet_window_starts_at_trusted_receipt(observer, lag, published, endpoint, window):
    obs, clock = observer
    packet = final()
    if not published:
        del packet["published_ms"]
    _, state, item = feed(obs, 2000 - lag, [packet])
    assert item is None and state["ms"] == 2000 - lag
    assert obs.quiet_since == 2000
    clock.return_value += 100
    feed(obs, 2100 - lag, [])
    assert obs.quiet_since == 2000
    assert wait_reason("assign", endpoint, False, 2000 + window - 1 - obs.quiet_since)
    assert wait_reason("assign", endpoint, False, 2000 + window - obs.quiet_since) is None


def test_backlog_cannot_bind_a_new_request_to_prior_pixels(observer):
    obs, clock = observer
    feed(obs, 1700, [])
    obs.form.observe = Mock(wraps=obs.form.observe)
    obs._read = lambda image, state: state
    for ms, events in ((1800, [final()]), (1900, [])):
        assert feed(obs, ms, events, editing=False)[2] is None
    obs.form.observe.assert_not_called()
    clock.return_value = 2110
    feed(obs, 2100, [], editing=False)
    obs.form.observe.assert_called_once()


def mixed_batch(kind):
    # ASR may seal one request and start another before the next audio poll.
    second = final(
        kind=kind,
        utterance_id=2,
        t0_ms=1920,
        end_ms=1980,
        published_ms=1990,
        text="Correction" if kind == "partial" else "",
    )
    return [final(), second]


@pytest.mark.parametrize("kind", ["onset", "partial", "final"])
def test_mixed_batch_revokes_now_but_cannot_bind_first_final_to_old_pixels(observer, kind):
    obs, clock = observer
    feed(obs, 1600, [])
    obs.chosen = object()
    obs.form.observe = Mock(wraps=obs.form.observe)
    obs._read = Mock(side_effect=lambda image, state: state)
    for ms, events in ((1700, mixed_batch(kind)), (1850, [])):
        assert feed(obs, ms, events, editing=False)[2] is None
        assert obs.speech.revision == 2 and obs.speech.sentences[0].id == 1
        assert obs.chosen is None and obs.quiet_since is None and obs.speech.current is None
        obs._read.assert_not_called()
        obs.form.observe.assert_not_called()
    # Later observations do not move the receipt boundary or create a quiet period.
    clock.return_value = 2070
    feed(obs, 2020, [], editing=False)
    obs.form.observe.assert_called_once()
    assert obs.quiet_since is None


@pytest.mark.parametrize("fault", ["time_gap", "speech_gap"])
def test_mixed_batch_still_invalidates_old_work_on_discontinuity(observer, fault):
    obs, _ = observer
    feed(obs, 1000, [])
    obs.form.audio_generation = obs.speech.discontinuities
    obs.form.targets["Harbor", "Length"] = ("assign", None, "30")
    obs.chosen = object()
    obs._read = Mock(side_effect=lambda image, state: state)
    events = mixed_batch("onset")
    if fault == "speech_gap":
        events.append(dict(kind="gap"))
    ms = 1300 if fault == "time_gap" else 1100
    _, _, item = feed(obs, ms, events, editing=False)
    assert not obs.form.targets and obs.chosen is None and item is None
    assert obs.quiet_since is None and obs.speech.current is None
    obs._read.assert_not_called()


@pytest.mark.parametrize("fault", ["time_gap", "speech_gap"])
def test_discontinuities_still_clear_old_work_while_waiting_for_new_pixels(observer, fault):
    obs, _ = observer
    feed(obs, 1000, [])
    obs.form.audio_generation = obs.speech.discontinuities
    obs.form.targets["Harbor", "Length"] = ("assign", None, "30")
    events = ([dict(kind="gap")] if fault == "speech_gap" else []) + [final()]
    ms = 1300 if fault == "time_gap" else 1100
    _, _, item = feed(obs, ms, events, editing=False)
    assert item is None and not obs.form.targets


@pytest.mark.parametrize("kind", ["onset", "partial", "gap"])
def test_late_pixels_do_not_delay_revocation(observer, kind):
    obs, clock = observer
    feed(obs, 1000, [final()])
    revision = obs.speech.revision
    clock.return_value = 2100
    feed(obs, 1100, [final(kind=kind, utterance_id=2, t0_ms=2000, end_ms=2040, published_ms=2090, text="")])
    assert obs.speech.revision > revision
    assert obs.quiet_since is None and obs.speech.current is None


@pytest.mark.parametrize(
    "bad",
    [
        dict(published_ms=float("nan")),
        dict(published_ms=float("inf")),
        dict(published_ms=None),
        dict(published_ms="1950"),
        dict(published_ms=2300),
        dict(published_ms=1899),
        dict(end_ms=float("nan")),
        dict(end_ms=-1),
        dict(end_ms=True),
        dict(t0_ms=1951),
    ],
)
def test_invalid_audio_clock_revokes_previous_request(observer, bad):
    obs, clock = observer
    feed(obs, 1600, [final()])
    clock.return_value = 2200
    with pytest.raises(ValueError):
        feed(obs, 1700, [final(utterance_id=2, **bad)])
    assert obs.quiet_since is None and obs.speech.current is None


@pytest.mark.parametrize("now", [float("nan"), float("inf"), 1000, 1999])
def test_receipt_clock_must_be_monotonic_and_cover_the_frame(observer, now):
    obs, clock = observer
    feed(obs, 1500, [final()])
    clock.return_value = now
    with pytest.raises(ValueError):
        feed(obs, 1600, [])
    assert obs.quiet_since is None


def test_published_order_cannot_go_backwards_in_a_batch(observer):
    obs, _ = observer
    with pytest.raises(ValueError):
        feed(obs, 1700, [final(), final(utterance_id=2, published_ms=1949)])
    assert obs.quiet_since is None and obs.speech.current is None


@pytest.mark.parametrize("quiet", [float("nan"), float("inf")])
def test_nonfinite_silence_does_not_open_the_gate(quiet):
    assert wait_reason("assign", False, False, quiet) == "listening"


@pytest.mark.parametrize("at", [1, 2])
def test_either_confirmation_check_can_revoke_a_ticket(at):
    changes = [dict(kind="onset")]
    poll = Mock(side_effect=[[]] * (at - 1) + [changes])
    report = SimpleNamespace(counts=Counter())
    pointer = FieldPointer(
        "", {}, None, None, None, poll, max_clicks=1, max_edits=1, report=report, permit=lambda _: True
    )
    pointer.observer = SimpleNamespace(speech=SimpleNamespace(revision=1))
    pointer.clock = SimpleNamespace(now=lambda: 1.01)
    pointer.asked = False
    f = Frame(b"one", 160, 100, 1, 1)
    pointer.pending = Ticket(BoundType(f, "30"), SimpleNamespace(newest=lambda: f), lambda: False, 2, 1)
    cmd = parse_line('type "30"', width=160, height=100)
    verdict = Verdict("confirm", "risk 1.00 >= 0.6", 1, 2, "local")
    assert not asyncio.run(pointer.confirm(cmd, verdict))
    assert pointer.deferred == changes and not report.counts["surface_permissions"]
