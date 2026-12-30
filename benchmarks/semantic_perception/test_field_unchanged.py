"""A missing non-target OCR value cannot become a usable fact."""

from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import pytest

if __package__:
    from . import field_recovery as recovery
    from .test_field_recovery import _whole
    from .test_field_transfer import example, tx
else:
    import field_recovery as recovery
    from test_field_recovery import _whole
    from test_field_transfer import example, tx


OLD = ("Ash", "Price")
TOKEN = ("copy", *OLD, "17", 2)
OFFER = dict(row="Oak", column="Size", kind="copy", value="8", token=("copy", "Oak", "Size", "8", 3))


def _frame(seq, sample=None, fault=""):
    state, fields, grid, image = _whole(seq, sample=sample, fault=fault)
    for cell in grid["cells"]:
        cell.setdefault("entry", False)
    for (row, col), cell in fields.items():
        cell.update(row_label=row, column_label=col)
    stamp = state["objects"][0]["evidence"]["text"].copy()
    for key, value in ((OLD, "17"), (("Fir", "Price"), "26")):
        cell = fields[key]
        x, y, r, b = cell["box"]
        cv.putText(image, value, (x + 8, y + 22), 0, 0.5, (180, 220, 215), 1)
        cell.update(entry=False, ink=True)
        if seq == 1 or fault == "literal" or (key != OLD and fault != "two") or fault == "conflict":
            uid = cell["row"] * 10 + cell["col"]
            text = "72" if fault == "conflict" and key == OLD else value
            cell.update(text=text, text_ids=[uid])
            state["objects"].append(dict(id=uid, box=[x + 5, y + 5, r - 5, b - 5], text=text,
                                         status="observed", evidence={"text": stamp.copy()}))
    old = fields[OLD]
    if fault == "corner":
        state["objects"].append(dict(id=987, box=[10, -22, 50, 1], text="X", status="observed",
                                     evidence={"text": stamp.copy()}))
    if fault == "empty":
        old["ink"] = False
    if fault == "entry":
        old["entry"] = True
    if fault == "flat":
        x, y, r, b = old["box"]
        image[y:b, x:r] = 35
    if fault == "odd_header":
        next(obj for obj in state["objects"] if obj["id"] == 41)["box"][0] = 79
    if fault == "misplaced":
        old["box"][0] += 1
    if fault == "mixed_target":
        next(obj for obj in state["objects"] if obj["id"] == 22)["evidence"]["text"]["seq"] -= 1
    if fault in ("epoch", "stream"):
        next(obj for obj in state["objects"] if obj["id"] == 41)["evidence"]["text"][fault] = -1
    if fault == "expired":
        state["expires_ms"] = state["ms"] - 1
    if fault == "outside":
        state["objects"].append(dict(id=988, box=[318, 135, 342, 155], text="X", status="observed",
                                     evidence={"text": stamp.copy()}))
    if fault == "changed_target":
        fields["Oak", "Size"]["text"] = "9"
    if fault == "no_image":
        image = None
    return state, fields, grid, image


def _start(token=TOKEN, prior="", baseline="", offer=OFFER):
    state, fields, grid, image = _frame(1, fault=prior)
    speech = SimpleNamespace(discontinuities=0)
    proof = recovery.expectation(state, speech, fields, offer, grid, image,
                                 verified_writes={OLD: token} if token else {})
    state, _, _, image = _frame(2, fault=baseline)
    if baseline != "skipped":
        assert proof.follows(state, speech, image)
    return proof, speech


def _step(proof, speech, seq, sample=None, fault="", delivered=False):
    state, fields, grid, image = _frame(seq, sample, fault)
    if fault == "pending":
        state["objects"] = []
        fields, grid = {}, None
    result = proof.check(state, speech, fields, grid, image, delivered=delivered)
    if fault == "":
        assert fields[OLD]["text"] == "" and fields[OLD]["text_ids"] == []
    return result


@pytest.mark.parametrize("prior", ["", "corner"])
def test_only_two_fresh_complete_publications_verify_the_new_write(prior):
    proof, speech = _start(prior=prior)
    assert _step(proof, speech, 3, fault="pending") == "wait"
    assert _step(proof, speech, 4, sample=2) == "wait"
    assert _step(proof, speech, 5, sample=2) == "wait"
    assert proof.first is None  # no early preview using an incomplete panel
    assert _step(proof, speech, 6, sample=4) == "verified"
    assert proof.first == 2


@pytest.mark.parametrize("token", [
    None, ("sum", *OLD, "17", 2), ("copy", *OLD, "71", 2), ("copy", "Fir", "Price", "17", 2),
])
def test_only_a_matching_verified_numeric_receipt_can_supply_a_witness(token):
    proof, speech = _start(token=token)
    assert _step(proof, speech, 3) == _step(proof, speech, 4) == "wait"


@pytest.mark.parametrize("fault", [
    "empty", "entry", "flat", "unknown", "ambiguous", "mixed", "odd_header",
    "no_image", "misplaced", "other_stream", "duplicate", "stale_grid", "stream", "epoch", "expired", "outside",
])
def test_unreliable_pre_write_location_or_evidence_disables_exception(fault):
    proof, speech = _start(prior=fault)
    assert _step(proof, speech, 3) == _step(proof, speech, 4) == "wait"


@pytest.mark.parametrize("fault", ["pixel", "skipped", "no_image", "expired"])
def test_cannot_skip_the_time_gap_baseline(fault):
    proof, speech = _start(baseline=fault)
    assert _step(proof, speech, 3) == _step(proof, speech, 4) == "wait"


@pytest.mark.parametrize("fault", [
    "pixel", "conflict", "misplaced", "mixed_target", "changed_target", "empty", "entry",
    "ambiguous", "edge", "mixed", "duplicate", "unknown", "missing_index", "other_stream",
    "stale_grid", "skip", "clock", "no_image", "pending", "interrupted", "two", "corner", "odd_header",
    "stream", "epoch", "expired",
])
def test_each_frame_is_required_and_a_conflict_permanently_drops_the_witness(fault):
    proof, speech = _start()
    assert _step(proof, speech, 3) == "wait"
    if fault != "skip":
        assert _step(proof, speech, 4, fault=fault) != "verified"
    assert _step(proof, speech, 5) == _step(proof, speech, 6) == "wait"


def test_failed_witness_does_not_replace_two_ordinary_readbacks():
    proof, speech = _start()
    assert _step(proof, speech, 3) == "wait"
    assert _step(proof, speech, 4, fault="literal") == "wait"
    assert _step(proof, speech, 5, fault="literal") == "verified"


def test_direct_delivery_cannot_inherit_or_seed_the_exception():
    proof, speech = _start()
    assert _step(proof, speech, 3) == "wait"
    assert _step(proof, speech, 4, delivered=True) == "wait"
    assert _step(proof, speech, 5) == _step(proof, speech, 6) == "wait"


def test_only_bound_copy_actions_can_use_the_witness():
    for action in (
        dict(OFFER, kind="assign", token=("assign", "Oak", "Size", "8", 3)),
        dict(OFFER, token=("copy", "Oak", "Price", "8", 3)),
        dict(OFFER, token=("copy", "Oak", "Size", "9", 3)),
    ):
        proof, _ = _start(offer=action)
        assert proof.unchanged is None


def test_later_clock_reset_audio_interruption_or_timeout_cannot_verify():
    proof, speech = _start()
    assert _step(proof, speech, 3) == "wait"
    speech.discontinuities += 1
    assert _step(proof, speech, 4) == "stale"
    proof, speech = _start()
    assert _step(proof, speech, 3) == "wait"
    assert _step(proof, speech, 4, fault="time") == "stale"


@pytest.mark.parametrize("receipt", ["seen", "sent", "stale", "both"])
def test_only_the_last_dispatched_and_verified_write_can_be_considered(receipt):
    transfer = example()
    transfer.fingerprint = (("Oak", "Fir", "Ash"), ("Size", "Price"))
    transfer.written[OLD] = TOKEN
    if receipt in ("sent", "both", "stale"):
        transfer.sent.add(TOKEN)
    if receipt in ("seen", "both", "stale"):
        transfer.verified.add(TOKEN)
    if receipt == "stale":
        transfer.written[OLD] = ("copy", *OLD, "17", 12)
    state, fields, grid, image = _frame(1)
    transfer.previous = (0, (OFFER["token"], tuple(fields["Oak", "Size"]["box"])))
    state["phase"] = "quiet"
    speech = SimpleNamespace(discontinuities=0, ready=True, sentences=[])
    with (
        patch.object(tx, "analyze_table", return_value=grid),
        patch.object(transfer, "_hear", return_value=True),
        patch.object(transfer, "_match", return_value=dict(OFFER, box=fields["Oak", "Size"]["box"])),
    ):
        assert transfer.observe(image, state, speech, None)
    assert bool(transfer.preview.unchanged) == (receipt == "both")
    transfer.receipt(OFFER)
    for seq in (2, 3, 4):
        state, fields, grid, image = _frame(seq)
        state["phase"] = "baseline" if seq == 2 else "quiet"
        with patch.object(tx, "analyze_table", return_value=grid):
            assert transfer.observe(image, state, speech, None) is None
        assert not transfer.early_copy and transfer.panel is None
        assert fields[OLD]["text"] == ""
        assert (OFFER["token"] in transfer.verified) == (receipt == "both" and seq == 4)
