"""A speculative choice cannot cause a write before the preceding readback."""

from concurrent.futures import Future
from types import SimpleNamespace
from unittest.mock import patch

import pytest
from freefall.perception import aligned_values

if __package__:
    from . import agent, field_transfer as tx
    from .test_field_transfer import example, field
else:
    import agent
    import field_transfer as tx
    from test_field_transfer import example, field


class Ready:
    def submit(self, fn, *args):
        job = Future()
        job.set_result(fn(*args))
        return job


def test_first_matching_readback_may_request_a_choice_but_cannot_authorize_input():
    transfer = example()
    rows, cols = ["Oak", "Elm"], ["Mass"]
    grid = dict(
        reason="observed",
        ambiguous=False,
        header_rows=[0],
        header_cols=[0],
        box=[10, 10, 120, 200],
        cells=[field(r, "Mass", "", i + 4) for i, r in enumerate(rows)],
    )
    dest = tx.get_fields(grid)
    a, b = [dict(row_label=r, column_label="Mass", value=v, confidence=0.92) for r, v in zip(rows, ["83", "45"])]
    voice = SimpleNamespace(id=1, text="Copy the mass of each tree", final=True, end_ms=50)
    speech = SimpleNamespace(sentences=[voice], ready=True, discontinuities=0, revision=1)
    transfer.handled.add(1)
    transfer.fingerprint = tuple(rows), tuple(cols)
    transfer._update(dict(copy=cols), voice, rows, cols)
    state = dict(stream="a", epoch=1, width=240, height=240, ms=100, seq=4, objects=[], reset=None, phase="quiet")
    with (
        patch.object(aligned_values, "locate", return_value=[a, b]),
        patch.object(tx, "analyze_table", return_value=grid),
    ):
        first = transfer._match(dest, rows, cols, [])
        transfer.preview = tx.expectation(state, speech, dest, first)
        transfer.receipt(first)

        def step(n, sample, **extra):
            obj = dict(
                id=9,
                box=[12, 100, 40, 120],
                text="83",
                status="tracked",
                evidence={"text": dict(seq=sample, ms=sample * 100)},
            )
            now = dict(state, epoch=2, seq=n, ms=n * 100, objects=[obj], **extra)
            return transfer.observe(None, now, speech, Ready())

        assert not step(5, 4, reset="time_gap")
        assert not step(6, 5) and not transfer.early_copy
        dest["Oak", "Mass"].update(text="83", entry=False, text_ids=[9])
        assert not step(7, 6)
        assert transfer.early_copy["row"] == "Elm" and transfer.early_copy["value"] == "45"
        assert not transfer.verified and transfer.recovery and not transfer.preview
        assert not step(8, 6) and not transfer.verified and not transfer.early_copy
        assert not step(9, 8) and first["token"] in transfer.verified
        assert not step(10, 9)
        assert step(11, 10)["row"] == "Elm"


@pytest.mark.parametrize("fault", ["none", "speech", "revision", "value", "row", "layout", "review", "wait"])
def test_cached_early_choice_is_conditional(fault):
    speech = SimpleNamespace(ready=True, revision=1)
    c = agent.Controller("", None, None, speech)
    c.workers.shutdown()
    c.workers = Ready()
    item = dict(kind="copy", row="Oak", column="Mass", voice=2, utterance="Copy mass", value="95", box=[], point=[7, 9])
    fields = c.fields = SimpleNamespace(plan={}, version=4, early_copy=item, observe=lambda *a: None)
    decision = dict(review=fault == "review", selection="wait" if fault == "wait" else "apply")
    with patch.object(agent.field_transfer, "choose", side_effect=lambda *a: dict(decision)) as choose:

        def poll():
            return c._fields(None, dict(expires_ms=1e15), None)

        assert not poll() and choose.call_count == 1
        assert not poll() and not c.proposed and choose.call_count == 1
        fields.early_copy = None
        current = dict(item, point=[8, 9])
        fields.observe = lambda *a: current
        if fault == "speech":
            speech.ready = False
        if fault == "revision":
            speech.revision += 1
        if fault == "value":
            current.update(value="84")
        if fault == "row":
            current.update(row="Ash")
        if fault == "layout":
            fields.version += 1
        command = poll()
        if fault == "none":
            assert command["points"] == [[8, 9]] and command["value"] == "95"
            assert choose.call_count == 1
        else:
            assert not command and not c.proposed


@pytest.mark.parametrize("sent", [False, True])
def test_only_successfully_dispatched_writes_request_two_immediate_distinct_samples(sent):
    c = agent.Controller("", None, None, SimpleNamespace(revision=1))
    c.workers.shutdown()
    c.workers = Ready()
    calls = []
    c.readers["text"] = lambda img: calls.append(img) or []
    c.stream = SimpleNamespace(
        sample=lambda img: SimpleNamespace(image=img, seq=img, ms=100 * img), annotate=lambda *a, **kw: 0
    )
    c.fields = SimpleNamespace(receipt=lambda item: None)
    c.latest = dict(seq=0, ms=0)
    c.proposed = dict(field=dict(kind="copy"))
    c.deadlines["text"] = 420
    c.receipt(dict(op="type", value="25"), sent=sent)
    for n in range(1, 5):
        c._read(n, dict(seq=n, ms=100 * n))
    assert calls == ([1, 2] if sent else [])


@pytest.mark.parametrize("changed", ["none", "panel", "frame"])
def test_delivery_view_is_consumed_only_by_that_ticks_frozen_panel(changed):
    c = agent.Controller("", None, None, SimpleNamespace(ready=True, revision=1))
    c.workers.shutdown()
    original = dict(objects=[], seq=42, ms=100, expires_ms=1e15)
    direct = dict(original, objects=[dict(text="Fresh")])
    old = SimpleNamespace(delivery=lambda *args: direct)
    views = []
    c.fields = SimpleNamespace(paused_panel=old, early_copy=None, observe=lambda i, s, *args: views.append(s))
    c.stream = SimpleNamespace(annotate=lambda *a, **kw: 1, accepted_text=lambda s: direct["objects"])
    c.readers = {"text": None}
    c.deadlines["text"] = 200
    sample = SimpleNamespace(ms=50, seq=41)
    c.jobs["text"] = (Ready().submit(lambda: [dict(text="Fresh")]), sample)
    c._read(None, original)
    if changed == "panel":
        c.fields.paused_panel = None
    frame = original if changed != "frame" else dict(original)
    assert not c._fields(None, frame, None) and not c._fields(None, frame, None)
    assert views[0] is (direct if changed == "none" else frame)
    assert views[1] is frame and not c.proposed and not original["objects"]
