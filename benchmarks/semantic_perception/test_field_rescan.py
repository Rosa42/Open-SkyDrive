"""A second uncached read can close one receipt. It can never fill a field."""

from copy import deepcopy
from types import SimpleNamespace

import numpy as np
import pytest

if __package__:
    from . import field_rescan as local
    from .test_field_unchanged import _frame, OFFER
    from .field_recovery import expectation
else:
    import field_rescan as local
    from test_field_unchanged import _frame, OFFER
    from field_recovery import expectation


def begin(*, changed_mark=False):
    voice = SimpleNamespace(ready=True, revision=3, discontinuities=0)
    state, fields, grid, image = _frame(1)
    if changed_mark:
        # A thin sign may be invisible to character recognition.
        image[140, 245:251] = 191
    proof = expectation(state, voice, fields, OFFER, grid, image)
    state, _, _, image = _frame(2)
    assert proof.follows(state, voice, image)
    assert proof.rescan is not None and proof.rescan.request
    return proof, voice


def step(proof, voice, i, fault="", *, reading=("17", .99), header=False):
    state, fields, grid, image = _frame(i, sample=i - 1, fault=fault if fault != "pixel" else "")
    if header:
        state, fields, grid, image = _frame(i, sample=i - 1, fault="literal")
        c = grid["cells"][2]
        state["objects"] = [o for o in state["objects"] if o["id"] != c["text_ids"][0]]
        c.update(text="", text_ids=[])
        for f in fields.values():
            if f["col"] == 2:
                f["column_labels"][0] = ""
    if fault == "pixel":
        image[1, 5] ^= 1
    if fault in ("divider", "crossed", "different"):
        edge = 239 if fault == "different" else (210 if fault == "crossed" else 238)
        grid["x_edges"][3] = edge
        for c in grid["cells"]:
            if c["col"] == 2:
                c["box"][2] = edge
            if c["col"] == 3:
                c["box"][0] = edge
    if fault == "revision":
        voice.revision += 1
    if fault == "audio":
        voice.discontinuities += 1
    if fault == "pending":
        voice.ready = False
    if fault == "generation":
        state["epoch"] += 1
    if fault == "target":
        fields["Oak", "Size"]["text"] = ""
    if fault == "deadline":
        state["ms"] += 4000
    if fault == "stale":
        state["expires_ms"] = state["ms"] - 1
    sample = SimpleNamespace(stream=state["stream"], epoch=state["epoch"],
                             seq=i - 1, ms=state["ms"] - 100, image=image)
    rows = [dict(text=o["text"], box=o["box"]) for o in state["objects"]]
    if fault == "raw":
        rows.append(dict(text="?", box=[250, 132, 287, 151]))
    if fault == "direct":
        state["objects"][0]["evidence"]["moving_text"] = {"seq": i - 1, "ms": sample.ms}
    saved = deepcopy((state, fields, grid, rows))
    calls = []

    def recognize(patches):
        assert len(patches) == 1 and 3 < patches[0].shape[0] < 32
        calls.append(1)
        return [reading]

    scan = proof.rescan
    batch = local.read(lambda image: rows, SimpleNamespace(recognize=recognize), scan.request, sample)
    assert batch.rows == rows
    if fault == "same_stamp":
        sample.seq -= 1
    if fault == "other_proof":
        batch = local.read(lambda image: rows, SimpleNamespace(recognize=recognize), begin()[0].rescan.request, sample)
    accepted = state["objects"][1:] if fault == "unaccepted" else state["objects"]
    scan.submit(state, sample, batch, accepted)
    if fault == "interrupted":
        state["reset"] = "time_gap"
    result = scan.check(proof, image, state, voice, grid)
    if fault != "interrupted":
        assert (state, fields, grid, rows) == saved
    return result, len(calls)


@pytest.mark.parametrize("header,reading", [(False, ("17", .991)), (True, ("C", .96))])
def test_only_two_post_action_reads_close_the_receipt(header, reading):
    proof, voice = begin()
    assert step(proof, voice, 3, header=header, reading=reading) == (False, 1)
    assert proof.first is None
    assert step(proof, voice, 4, header=header, reading=reading) == (True, 1)
    assert proof.first == 2
    assert not proof.rescan.request


@pytest.mark.parametrize("fault", [
    "conflict", "two", "raw", "direct", "target", "pixel", "pending", "revision", "audio", "generation",
    "deadline", "stale", "interrupted", "unaccepted", "same_stamp", "other_proof", "empty", "entry", "flat",
    "odd_header", "mixed_target", "wrong_seq",
])
def test_invalid_receipt_cannot_be_salvaged(fault):
    proof, voice = begin()
    assert not step(proof, voice, 3)[0]
    assert not step(proof, voice, 5 if fault == "wrong_seq" else 4, fault)[0]
    assert proof.first is None and not proof.rescan.request


@pytest.mark.parametrize("answer", [("71", .99), ("17", .7), ("17", float("nan")), ("17", 1.1),
                                     (" 17", .99), ("17.", .99), ("", .99), (None, None)])
def test_low_confidence_or_changed_number_cannot_confirm(answer):
    proof, voice = begin()
    assert not step(proof, voice, 3)[0]
    assert not step(proof, voice, 4, reading=answer)[0]
    assert not proof.rescan.request


def test_no_ocr_for_blank_or_multiple_missing_sites():
    proof, voice = begin()
    assert step(proof, voice, 3, "two") == (False, 0)
    assert local.ink_patch(np.full((35, 80, 3), 190, np.uint8)) is None


def test_matching_recognition_cannot_hide_a_changed_sign():
    proof, voice = begin(changed_mark=True)
    assert not step(proof, voice, 3)[0]
    assert not proof.rescan.request


def test_never_supply_label_or_value_to_ocr():
    proof, _ = begin()
    assert "Oak" not in repr(proof.rescan.request) and "Price" not in repr(proof.rescan.request)
    assert "17" not in repr(proof.rescan.request)


@pytest.mark.parametrize("second", ["divider", "different", "crossed"])
def test_remeasured_divider_requires_identical_ownership_and_two_equal_new_grids(second):
    proof, voice = begin()
    assert not step(proof, voice, 3, "divider")[0]
    assert proof.rescan.request
    assert step(proof, voice, 4, second)[0] == (second == "divider")


def test_crossing_cannot_start_the_witness():
    proof, voice = begin()
    assert not step(proof, voice, 3, "crossed")[0]
    assert not proof.rescan.request


@pytest.mark.parametrize("fault", ["ok", "full_first", "still_old", "overlap", "conflict", "reset", "revision"])
def test_annotate_reaches_public_view_exactly_one_tick_later(fault):
    proof, voice = begin()
    scan = proof.rescan
    for i in range(3, 9):
        source = 2 if i <= 5 else (4 if i <= 7 else 6)
        if fault == "still_old" and i == 6:
            source = 2
        state, _, grid, image = _frame(i, sample=source, fault="literal" if i <= 5 and fault == "full_first" else "")
        if i in (5, 7):
            _, _, _, captured = _frame(i - 1)
            sample = SimpleNamespace(stream="local", epoch=2, seq=i - 1, ms=100 * (i - 1) + 300, image=captured)
            accepted = _frame(i, sample=i - 1)[0]["objects"]
            rows = [dict(text=o["text"], box=o["box"]) for o in accepted]
            engine = SimpleNamespace(recognize=lambda _: [("17", .99)])
            batch = local.read(lambda _, rows=rows: rows, engine, scan.request, sample)
            scan.submit(state, sample, batch, accepted)
            if fault == "overlap":
                scan.submit(state, sample, batch, accepted)
            if fault == "conflict":
                grid["cells"][10]["text"] = "2"
        if i == 6:
            if fault == "reset":
                state["reset"] = "time_gap"
            if fault == "revision":
                voice.revision += 1
        done = scan.check(proof, image, state, voice, grid)
        if not scan.request:
            break
    assert not scan.request
    assert done == (fault in ("ok", "full_first"))
    if done:
        assert i == 8 and proof.first == 4


def test_worker_receipt_does_not_enter_the_shared_view_or_dispatch(monkeypatch):
    if __package__:
        from . import agent, field_transfer
    else:
        import agent
        import field_transfer

    proof, speech = begin()
    speech.update = lambda events: None
    speech.sentences = ()
    trace = []
    controller = agent.Controller("", None, None, speech, log=lambda **row: trace.append(row))
    transfer = controller.fields = field_transfer.Transfer("", {}, controller.log)
    transfer.recovery = proof
    transfer.sent.add(proof.token)
    recognized = []
    engine = SimpleNamespace(recognize=lambda patches: recognized.append(len(patches)) or [("17", .99)])
    controller.reader = SimpleNamespace(engine=engine)
    controller.readers["text"] = lambda image: [
        dict(text=o["text"], box=o["box"]) for o in _frame(3)[0]["objects"]
    ]
    public = []

    def publish(sample, rows, *, kind):
        public.extend(rows)
        return len(rows)

    controller.stream = SimpleNamespace(
        feed=lambda *_: state,
        sample=lambda img: SimpleNamespace(stream="local", epoch=2, seq=state["seq"], ms=state["ms"], image=img),
        annotate=publish,
        accepted_text=lambda sample: _frame(sample.seq)[0]["objects"],
    )
    monkeypatch.setattr(agent, "measure_grid", lambda image: None)
    monkeypatch.setattr(agent, "now", lambda: state["ms"])
    monkeypatch.setattr(field_transfer, "analyze_table", lambda *a, **kw: grid)
    try:
        for i in range(3, 9):
            state, _, grid, image = _frame(i, sample=2 if i < 5 else (3 if i < 8 else 6))
            state.update(phase="quiet", expires_ms=state["ms"] + 120)
            if i == 6:
                controller.deadlines.clear()
            assert controller.tick(image, state["ms"], []) is None
            if "text" in controller.jobs:
                controller.jobs["text"][0].result(timeout=2)
            assert controller.proposed is None
            assert not transfer.early_copy and not transfer.panel and not transfer.preview
            assert bool(transfer.verified) == (i == 8)
        assert recognized == [1, 1]
        assert transfer.verified == {proof.token} and not transfer.recovery
        assert [r["first"] for r in trace if r.get("local_read")] == [3]
        assert public and all(o["text"] != "17" for o in public)
        assert not controller.field_choices and not controller.jobs
    finally:
        controller.close()
