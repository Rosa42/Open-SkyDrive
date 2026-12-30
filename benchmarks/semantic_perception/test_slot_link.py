"""A visual search hint is local, revocable and cannot generate a fact on its own."""

from types import SimpleNamespace

import numpy as np
import pytest

if __package__:
    from . import slot_actions
else:
    import slot_actions


def _frame(n):
    im = np.random.default_rng(9).integers(0, 240, (160, 220, 3), dtype=np.uint8)
    return SimpleNamespace(seq=n, ms=500 * n, image=im, stream="a", epoch=3)


def _reading(*, subject=None):
    symbol = (43, 15, 80, 38)
    box = dict(
        kind="bubble",
        subject=subject,
        missing=[] if subject else ["subject"],
        ambiguous=False,
        fragments=[dict(kind="tag", box=symbol, stroke=None)],
    )
    clauses = [dict(kind="request", subject=subject, tag=symbol)] if subject else []
    return dict(bubble=box, clauses=clauses, proofs=[None] if clauses else [])


@pytest.mark.parametrize("fault", ["none", "audio", "cleared", "overrun"])
def test_locator_runs_on_private_sample_and_is_rechecked_at_delivery(fault, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident

    calls = []
    main = get_ident()
    source = (35, 59, 96, 120)
    monkeypatch.setattr(slot_actions, "read", lambda f, *a: _reading(subject=source if f.seq == 1 else None))

    def detect(*args):
        calls.append(get_ident())
        return source

    monkeypatch.setattr(slot_actions, "slot_subject", SimpleNamespace(capture=detect, recover=detect))
    slots = slot_actions.Slots(dict(confirm=False), lambda **x: None)
    slots.epoch = "a", 3
    with ThreadPoolExecutor(max_workers=1) as pool:
        for n in (1, 2):
            frame = _frame(n)
            slots.submit(frame, [], pool, audio=0)
            slots.job[0].result(timeout=3)
            assert len(calls) == n and main not in calls
            if n == 2:
                if fault == "cleared":
                    slots._clear()
                elif fault == "overrun":
                    slots.submit(_frame(3), [], pool, audio=0)
            voice = SimpleNamespace(discontinuities=int(fault == "audio" and n == 2))
            state = dict(seq=n + 1, ms=frame.ms + 90, epoch=frame.epoch, stream=frame.stream, phase="quiet")
            assert slots.observe(frame.image, state, voice) is None
    assert len(calls) == 2
    assert len(slots.history.rows) == (2 if fault == "none" else 0 if fault == "cleared" else 1)


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "source",
        "epoch",
        "same",
        "expired",
        "audio",
        "unobserved",
        "unknown",
        "extra",
        "no_match",
        "update",
        "no_audio",
        "reset",
        "no_subject",
        "stale_delivery",
    ],
)
def test_only_live_request_can_recover_its_subject(monkeypatch, fault):
    source = (35, 59, 96, 120)
    moved = (36, 59, 97, 120)
    log = []
    slots = slot_actions.Slots(dict(confirm=False), lambda **row: log.append(row))
    # Keep the independent current-frame detector live on the empty image.
    monkeypatch.setattr(slot_actions.slot_subject, "capture", lambda *a: object())
    monkeypatch.setattr(slot_actions.slot_subject, "recover", lambda *a: moved if fault != "no_match" else None)
    slots.ingest(_frame(1), _reading(subject=source), audio=0)
    assert len(slots.history.rows) == 1
    frame = _frame(3)
    reading = _reading()
    audio = 0
    if fault == "source":
        frame.stream = "b"
    elif fault == "epoch":
        frame.epoch += 1
    elif fault == "same":
        frame = _frame(1)
    elif fault == "expired":
        frame.ms = 1901
    elif fault == "audio":
        audio += 1
    elif fault == "unobserved":
        slots.ingest(_frame(2), dict(clauses=[]), audio=audio)
    elif fault == "unknown":
        reading["bubble"]["ambiguous"] = True
    elif fault == "extra":
        reading["bubble"]["fragments"].append(dict(kind="text", box=(1, 1, 10, 10), text="not"))
    elif fault == "update":
        reading["revision"] = [dict(text="change")]
    elif fault == "no_audio":
        audio = None
    elif fault == "reset":
        slots._clear()
    elif fault == "no_subject":
        reading["bubble"]["missing"].append("pointer")
    elif fault == "stale_delivery":
        slots.version += 1
    slots.ingest(frame, reading, audio=audio)
    reports = [x for x in log if x["event"] == "slot_evidence"]
    if fault != "none":
        assert len(reports) == 1
        return
    assert len(reports) == len(slots.history.rows) == 2
    assert reports[-1]["clauses"][0]["subject"] == moved
    assert not reading["clauses"] and reading["bubble"]["subject"] is None
    # An inferred site is never a new source of authority.
    slots.ingest(_frame(4), _reading(), audio=0)
    assert len(slots.history.rows) == 2
