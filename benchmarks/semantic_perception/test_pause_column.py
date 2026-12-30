"""Synthetic checks for one untranscribed secondary heading after a full read."""

from types import SimpleNamespace

import pytest

if __package__:
    from . import field_pause
    from .test_field_recovery import _wide
else:
    import field_pause
    from test_field_recovery import _wide


def _snapshot(q, batch, *, missing=None, fault=""):
    state, fields, grid, image = _wide(q, sample=batch, missing=missing, fault=fault)
    state["phase"] = "quiet"
    for c in grid["cells"]:
        c.setdefault("entry", False)
    if fault == "placeholder":
        next(c for c in grid["cells"] if c["row"] == 0 and c["col"] == 3)["text"] = "?"
    if fault == "changed_body":
        fields["Oak", "Size"]["text"] = "9"
    if fault == "changed_row":
        fields["Fir", "Price"]["row_labels"] = ["45", "Fir"]
    if fault == "wrong_stamp":
        state["objects"][0]["evidence"]["text"]["epoch"] = state["epoch"] + 1
    if fault == "wrong_column":
        fields["Oak", "Price"]["column_labels"][1] = "Cost"
    if fault == "neighbor":
        other = next(c for c in grid["cells"] if c["row"] == 0 and c["col"] == 4)
        other.update(text="", text_ids=[])
        state["objects"] = [o for o in state["objects"] if o["id"] != 4]
    if fault == "gap":
        state["epoch"] += 1
    return state, fields, grid, image


def _open(fault=""):
    voice = SimpleNamespace(discontinuities=0)
    state, fields, grid, image = _snapshot(4, 4)
    if fault == "nonconsecutive":
        header = next(c for c in grid["cells"] if c["row"] == 0 and c["col"] == 3)
        header["text"] = "Y"
        next(o for o in state["objects"] if o["id"] == 3)["text"] = "Y"
        for c in fields.values():
            if c["col"] == 3:
                c["column_labels"][0] = "Y"
    fingerprint = tuple(sorted({r for r, _ in fields})), tuple(sorted({c for _, c in fields}))
    proof = field_pause.capture(image, state, voice, grid, fields, fingerprint)
    state, _, _, image = _snapshot(5, 4)
    assert proof and proof.follows(image, state, voice)
    return proof, voice


def test_missing_auxiliary_column_requires_two_new_samples_and_supplies_no_data():
    proof, voice = _open()
    original = proof.register
    state, fields, grid, image = _snapshot(6, 5)
    assert proof.check(image, state, voice, grid, fields) == "wait"
    state, fields, grid, image = _snapshot(7, 6, missing=3)
    assert proof.check(image, state, voice, grid, fields) == "verified"
    assert proof.register == original
    assert fields["Oak", "Price"]["column_labels"][0] == ""
    assert not next(c for c in grid["cells"] if c["row"] == 0 and c["col"] == 3)["text_ids"]


@pytest.mark.parametrize(
    "fault",
    [
        "same_batch",
        "first_incomplete",
        "first_mixed",
        "skip",
        "gap",
        "interrupted",
        "expired",
        "audio",
        "wrong_stamp",
        "other_stream",
        "edge",
        "clock",
        "mixed",
        "stale_grid",
        "pixel",
        "not_header",
        "outer",
        "blank",
        "duplicate",
        "unknown",
        "inconsistent",
        "ambiguous",
        "changed_body",
        "changed_row",
        "wrong_column",
        "neighbor",
        "placeholder",
        "nonconsecutive",
    ],
)
def test_no_recovery_from_conflict_or_incomplete_evidence(fault):
    proof, voice = _open(fault)
    state, fields, grid, image = _snapshot(
        6, 5, missing=3 if fault == "first_incomplete" else None, fault="mixed" if fault == "first_mixed" else ""
    )
    first = proof.check(image, state, voice, grid, fields)
    if first == "stale":
        return
    assert first == "wait"
    state, fields, grid, image = _snapshot(
        8 if fault == "skip" else 7,
        5 if fault == "same_batch" else 6,
        missing=4 if fault == "outer" else 3,
        fault=fault,
    )
    if fault == "audio":
        voice.discontinuities += 1
    if fault == "expired":
        state["expires_ms"] = state["ms"] - 1
    assert proof.check(image, state, voice, grid, fields) != "verified"
