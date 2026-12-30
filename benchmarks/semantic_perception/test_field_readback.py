"""Strict readback ablations on one immutable, labeled table."""

from types import SimpleNamespace

import pytest

if __package__:
    from . import field_readback as back
    from .test_field_recovery import _whole, _write, _read
else:
    import field_readback as back
    from test_field_recovery import _whole, _write, _read


def _start():
    proof, speech = _write()
    assert _read(proof, speech, 3, sample=2) == "wait"
    assert proof.first == 2 and proof.table.reference
    return proof, speech


def test_drop_from_first_publication_is_never_an_extra_confirmation():
    proof, speech = _start()
    for seq, stamp in ((4, 2), (5, 2), (6, 5), (7, 5)):
        assert _read(proof, speech, seq, sample=stamp, absent=(3, 4)) == "wait"
        assert proof.first == 2
    assert _read(proof, speech, 8, sample=7) == "verified"


@pytest.mark.parametrize(
    "fault",
    [
        "different_rows",
        "lost_target",
        "later_loss",
        "older_again",
        "same_stamp_full",
        "new_name",
        "clock",
        "pixel",
        "hidden_value",
        "other_stream",
        "missing_index",
        "no_ink",
        "mixed",
        "unknown",
        "duplicate",
        "ambiguous",
        "time",
        "interrupted",
        "identity",
        "empty",
        "different_track",
        "changed_ink",
    ],
)
def test_same_stamp_fragment_cannot_bridge_further_loss_or_contradiction(fault):
    proof, speech = _start()
    assert _read(proof, speech, 4, sample=2, absent=(3,)) == "wait"
    if fault in ("later_loss", "older_again"):
        assert _read(proof, speech, 5, sample=4, absent=(3,)) == "wait"
    n = 6 if fault in ("later_loss", "older_again") else 5
    sample = {"later_loss": 5, "different_rows": 4}.get(fault, 2)
    missing = {"different_rows": (4,), "lost_target": (2,), "same_stamp_full": ()}.get(fault, (3,))
    state, fields, grid, image = _whole(n, sample=sample, absent=missing, fault=fault)
    if fault == "identity":
        speech.discontinuities += 1
    if fault == "empty":
        fields.clear()
    if fault == "changed_ink":
        next(c for c in grid["cells"] if c["row"] == 3 and c["col"] == 1)["ink"] = False
    if fault == "different_track":
        cell = fields[proof.token[1:3]]
        obj = next(o for o in state["objects"] if o["id"] == cell["text_ids"][0])
        obj["id"] = cell["text_ids"][0] = 555
    result = proof.check(state, speech, fields, grid=grid, image=image)
    if fault in ("identity", "time"):
        assert result == "stale"
    else:
        assert result == "wait" and proof.table is None
        # A complete re-projection may restart the ordinary two-reading
        # checkpoint. It must never count twice under the same OCR stamp.
        next_sample = sample if fault == "same_stamp_full" else n + 1
        assert _read(proof, speech, n + 1, sample=next_sample) == "wait"


def _delivery(monkeypatch, fault=""):
    proof, speech = _start()
    for seq in range(4, 7):
        assert _read(proof, speech, seq, sample=4, absent=(3, 4)) == "wait"
    state, fields, grid, image = _whole(7, sample=4, absent=(3, 4))
    received, expected, full, _ = _whole(7, sample=6)
    sample = SimpleNamespace(stream=state["stream"], epoch=state["epoch"], seq=6, ms=900)
    for (row, col), c in expected.items():
        c.update(row_label=row, column_label=col)
    approved = received["objects"]
    raw = [dict(box=list(o["box"]), text=o["text"]) for o in approved]
    if fault == "extra_raw":
        raw.append(dict(raw[0]))
    if fault == "duplicate":
        approved.append(dict(approved[0]))
    if fault == "missing_raw":
        raw.pop()
    if fault == "rejected":
        approved.pop()
    if fault == "mixed":
        approved[0]["evidence"]["text"] = dict(seq=5, ms=800)
    if fault == "repeated":
        sample.seq, sample.ms = 4, 700
    if fault == "epoch":
        sample.epoch += 1
    if fault == "clock":
        sample.ms += 1
    if fault == "late":
        state["ms"] += 1500
    if fault == "pixel":
        image[-1, -1, 0] ^= 1
    if fault == "changed_grid":
        grid["x_edges"][-2] += 1
    if fault == "changed_cell":
        grid["cells"][0]["ink"] = True
    if fault == "changed_track":
        state["objects"][0]["id"] = 555
    if fault == "other_stream":
        state["stream"] = "other"
    if fault == "damaged":
        full["cells"][-1]["ambiguous"] = True
    if fault == "changed_target":
        expected[proof.token[1:3]]["text"] = "9"
    if fault == "moved_number":
        raw[0]["box"] = raw[1]["box"]
    if fault == "raw_wrong_name":
        raw[0]["text"] = "Another"
    if fault == "outside":
        raw.append(dict(text="Outside", box=[390, 15, 400, 23]))
    if fault == "no_gap":
        proof.table.gap = None
    if fault == "unrelated_guard":
        proof.unchanged = object()
    if fault == "skipped":
        state["seq"] += 1
    if fault == "unseen":
        proof.table.times.pop(6)
    if fault == "unverified_first":
        proof.first = None
    if fault == "reset":
        state["reset"] = "time_gap"
    table = proof.table
    table.submit(state, sample, approved, raw)
    if fault == "different_frame":
        state = dict(state, seq=state["seq"] + 1)
    monkeypatch.setattr(back, "analyze_table", lambda *args, **opts: full)
    direct = table.delivered(state, grid, image, proof, None)
    assert table.delivered(state, grid, image, proof, None) is None
    return proof, speech, direct, image


@pytest.mark.parametrize("fault", ["", "outside"])
def test_delivered_complete_read_is_single_use_and_only_the_checkpoint_verifies(monkeypatch, fault):
    proof, speech, direct, image = _delivery(monkeypatch, fault)
    assert direct and proof.first == 2
    state, grid, fields = direct
    assert proof.check(state, speech, fields, grid, image) == "verified"


@pytest.mark.parametrize(
    "fault",
    [
        "extra_raw",
        "duplicate",
        "missing_raw",
        "rejected",
        "mixed",
        "repeated",
        "epoch",
        "clock",
        "late",
        "pixel",
        "changed_grid",
        "changed_cell",
        "changed_track",
        "other_stream",
        "damaged",
        "changed_target",
        "moved_number",
        "raw_wrong_name",
        "no_gap",
        "skipped",
        "unseen",
        "unverified_first",
        "reset",
        "different_frame",
        "unrelated_guard",
    ],
)
def test_early_delivery_must_not_hide_a_veto(monkeypatch, fault):
    assert _delivery(monkeypatch, fault)[2] is None


@pytest.mark.parametrize("fault", ["none", "voice_gap", "unaccepted", "missing", "timed_out", "expired"])
def test_controller_delivery_only_clears_the_acknowledged_write(monkeypatch, fault):
    """Exercise both hooks without a worker, model, or real input."""
    if __package__:
        from . import agent, field_transfer as tx
    else:
        import agent
        import field_transfer as tx
    proof, speech = _start()
    assert _read(proof, speech, 4, sample=2, absent=(4,)) == "wait"
    for seq in (5, 6):
        assert _read(proof, speech, seq, sample=4, absent=(4,)) == "wait"
    out = []
    controller = tx.Transfer("", {}, lambda **e: out.append(e))
    controller.audio_generation = speech.discontinuities
    controller.recovery = proof
    controller.fingerprint = (("Oak", "Fir", "Ash"), ("Size", "Price"))
    speech.ready = False
    if fault == "voice_gap":
        speech.discontinuities += 1
    state, _, fragment, image = _whole(7, sample=4, absent=(4,))
    current, _, grid, _ = _whole(7, sample=6)
    for g in (fragment, grid):
        for field in g["cells"]:
            if not field["header"]:
                field.update(row_label=field["row_labels"][-1], column_label=field["column_labels"][-1])
    for c in fragment["cells"]:
        if c["row"] == 4 and not c["header"]:
            c["row_label"] = ""
    state["phase"] = "quiet"
    sample = SimpleNamespace(stream=state["stream"], epoch=state["epoch"], seq=6, ms=900)
    items = current["objects"]
    raw = [dict(text=o["text"], box=o["box"]) for o in items]
    if fault == "missing":
        items.pop()
    if fault == "timed_out":
        state["ms"] += 3600
    if fault == "expired":
        state["expires_ms"] = state["ms"] - 1
    mock = SimpleNamespace(
        jobs={"text": (SimpleNamespace(done=lambda: True, result=lambda: raw), sample)},
        readers={"text": None},
        fields=controller,
        edits=None,
        slots=None,
        label_proof=None,
        signal_actions=None,
        deadlines={"text": 10000},
        log=lambda **kw: None,
        stream=SimpleNamespace(
            annotate=lambda *a, **kw: 0 if fault == "unaccepted" else len(items), accepted_text=lambda *_: items
        ),
    )
    agent.Controller._read(mock, image, state)
    assert mock.direct_form is None
    monkeypatch.setattr(tx, "analyze_table", lambda *a, **k: fragment)
    monkeypatch.setattr(back, "analyze_table", lambda *a, **k: grid)
    assert controller.observe(image, state, speech, None) is None
    assert controller.early_copy is None and controller.panel is None
    if fault == "none":
        assert controller.verified == {proof.token}
        assert controller.recovery is None and out[-1]["delivered"] is True
    else:
        assert not controller.verified
