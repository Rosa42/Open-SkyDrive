"""Synthetic direct OCR deliveries with the controller's read-before-observe order."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

if __package__:
    from .agent import Controller
    from .association_actions import Associations
    from .test_association_icons import study
    from .test_records import caption
else:
    from agent import Controller
    from association_actions import Associations
    from test_association_icons import study
    from test_records import caption


def frame(seq, *, epoch=2, marker="Team", icons=(0, 1, 2), reset=None, stamp=None):
    image, state = study(icons)
    if marker:
        caption(image, state, marker, 380, 28)
    ms = seq * 100
    state.update(seq=seq, ms=ms, expires_ms=ms + 150, epoch=epoch, reset=reset,
                 phase="baseline" if reset else "quiet")
    for o in state["objects"]:
        if o.get("text"):
            o["evidence"] = {"text": dict(seq=stamp, ms=stamp * 100)} if stamp else {}
    if not stamp:
        state["objects"] = [o for o in state["objects"] if not o.get("text")]
    return image, state


def begin(*, reset="time_gap", during=True, enabled=True):
    events = []
    speech = SimpleNamespace(ready=True, sentences=[], revision=1, discontinuities=0)
    settings = {"recover_observations": True} if enabled else {}
    controller = Associations(dict(match=None), lambda **e: events.append(e), **settings)
    for i in (7, 8):
        controller.observe(*frame(i, epoch=1, stamp=i - 1), speech, None)
    assert controller.memory.current and controller.learning and controller.markers
    if not during:
        controller.learning = False
    controller.observe(*frame(11, reset=reset), speech, None)
    assert not controller.memory.original and not controller.memory.icons
    return controller, speech, events


def deliver(c, speech, start, end, *, fault="", epoch=2):
    _, current = frame(end, epoch=epoch)
    marker = {"no_context": "", "new_context": "Section"}.get(fault, "Team")
    icons = (1, 0, 2) if fault == "icons" else (0, 1, 2)
    evidence, snap = frame(end, marker=marker, icons=icons, epoch=epoch, stamp=start)
    direct = [o for o in snap["objects"] if o.get("text")]
    if fault == "value":
        direct[1]["text"] = "Other"
    if fault == "projection":
        direct[0]["evidence"]["moving_text"] = direct[0]["evidence"]["text"]
    if fault == "stale":
        direct[0]["evidence"]["text"]["seq"] -= 1
    if fault == "competing":
        current["objects"].append(dict(direct[0], text="Different"))
    rows = [dict(text=o["text"], box=o["box"]) for o in direct]
    if fault == "partial":
        direct.pop()
    sample = SimpleNamespace(stream="v", epoch=epoch, seq=start, ms=start * 100)
    before = deepcopy(current)
    expedite = c.submit_fresh(evidence, current, speech, sample, lambda _: direct, rows)
    assert current == before
    assert not c.memory.current and not c.offer
    return expedite, evidence, current


def first(c, speech):
    image, state = frame(12)
    assert c.begin_fresh(state, speech)
    assert not c.observe(image, state, speech, None)
    expedite, image, state = deliver(c, speech, 12, 13)
    assert expedite and c.begin_fresh(state, speech)
    assert not c.observe(image, state, speech, None)
    assert not c.memory.current


def test_two_current_direct_reads_finish_before_regular_sampling_deadline():
    c, speech, events = begin()
    first(c, speech)
    expedite, image, state = deliver(c, speech, 13, 14)
    assert not expedite and not c.begin_fresh(state, speech)
    assert not c.observe(image, state, speech, None)
    assert c.memory.current == {"user0": "folder", "user1": "archive", "user2": "calendar"}
    assert c.memory.since == state["ms"] and not c.memory.answered
    assert [x["seq"] for x in events if x["event"] == "learn"] == [8, 14]
    assert [x["capture"] for x in events if x["event"] == "relation_resample"] == [12]
    assert [(x["first"], x["second"]) for x in events if x["event"] == "relation_reobserved"] == [(12, 13)]
    assert state["ms"] < 1200 + 420


@pytest.mark.parametrize("fault", ["partial", "stale", "value", "icons", "no_context",
                                   "new_context", "competing", "projection"])
def test_disagreement_never_completes_study(fault):
    c, speech, _ = begin()
    first(c, speech)
    expedite, image, state = deliver(c, speech, 13, 14, fault=fault)
    assert not expedite and not c.observe(image, state, speech, None)
    assert not c.memory.original


@pytest.mark.parametrize("fault", ["gap", "speech", "partial", "replay", "epoch", "late", "different_tick"])
def test_revocation_and_delivery_boundaries(fault):
    c, speech, _ = begin()
    first(c, speech)
    if fault == "speech":
        speech.revision += 1
    if fault == "partial":
        speech.ready = False
    if fault == "gap":
        c.interrupt(frame(14)[1], {"kind": "gap"})
    expedite, image, state = deliver(c, speech, 12 if fault == "replay" else 13,
                                     27 if fault == "late" else 14, epoch=3 if fault == "epoch" else 2)
    if fault == "different_tick":
        image, state = frame(15)
    assert not expedite and not c.observe(image, state, speech, None)
    assert not c.memory.current


def test_only_learning_time_gaps_schedule_and_early_reset_starts_from_zero():
    for kwargs in (dict(enabled=False), dict(reset="resize"), dict(reset="missing_frame"), dict(during=False)):
        c, speech, _ = begin(**kwargs)
        assert not c.begin_fresh(frame(12)[1], speech)
    c, speech, _ = begin()
    first(c, speech)
    c.observe(*frame(16, epoch=3, reset="time_gap"), speech, None)
    assert c.begin_fresh(frame(17, epoch=3)[1], speech)
    expedite, image, state = deliver(c, speech, 17, 18, epoch=3)
    assert expedite and not c.observe(image, state, speech, None)
    assert not c.memory.current


def test_changed_source_or_elapsed_window_never_restarts_reads():
    for stream, seq in (("another", 15), ("v", 42)):
        c, speech, _ = begin()
        first(c, speech)
        image, state = frame(seq, epoch=3, reset="time_gap")
        state["stream"] = stream
        c.observe(image, state, speech, None)
        assert not c.begin_fresh(dict(frame(seq + 1, epoch=3)[1], stream=stream), speech)
        assert not c.memory.original


def test_prior_epoch_inflight_receipt_cannot_count_or_claim_an_uncached_read():
    c, speech, _ = begin()
    _, state = frame(12)
    old = SimpleNamespace(stream="v", epoch=1, seq=10, ms=1000)
    assert not c.submit_fresh(None, state, speech, old, None, [])
    first(c, speech)
    assert not c.memory.current


@pytest.mark.parametrize("enabled", [True, False])
def test_serial_controller_reads_fresh_twice_or_preserves_the_normal_cadence(enabled):
    from freefall.perception.semantic import SemanticStream

    observer, speech, events = begin(enabled=enabled)
    image, layout = frame(12, stamp=11)
    labels = [o for o in layout["objects"] if o.get("text")]
    batches = []

    def recognize(crops):
        batches.append(len(crops))
        return [(o["text"], 0.99) for o in labels[:len(crops)]]

    ocr = SimpleNamespace(detect=lambda _: [o["box"] for o in labels], recognize=recognize)
    app = Controller("", None, None, speech, ocr=ocr)
    try:
        app.recover_observations = enabled
        app.associations = observer
        app.stream = SemanticStream("v", max_gap_ms=250, detector=lambda _, limit: ())
        app.stream.feed(image, 800, seq=10)
        assert app.stream.feed(image, 1100, seq=11)["reset"] == "time_gap"
        app.reader.read(image)  # The ordinary reader already holds all crops.
        batches.clear()
        for seq in (12, 13, 14):
            state = app.stream.feed(image, seq * 100, seq=seq)
            app._read(image, state)
            assert not observer.observe(image, state, speech, app.workers)
            if "text" in app.jobs:
                app.jobs["text"][0].result(timeout=3)
        assert batches == ([len(labels), len(labels)] if enabled else [0])
        assert bool(observer.memory.current) is enabled
        assert [e["seq"] for e in events if e["event"] == "learn"] == ([8, 14] if enabled else [8])
        assert not app.proposed
    finally:
        app.close()
