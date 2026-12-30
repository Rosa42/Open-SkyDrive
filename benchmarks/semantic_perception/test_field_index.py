"""A readback may reveal a formerly unrecognized, non-target row number."""

from types import SimpleNamespace

import pytest

if __package__:
    from . import field_recovery as recovery
    from .test_field_recovery import _numbered
else:
    import field_recovery as recovery
    from test_field_recovery import _numbered


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "target",
        "too_many",
        "duplicate",
        "new_value",
        "name",
        "renumber",
        "mixed",
        "stale",
        "prior_ambiguous",
        "old",
        "drift",
        "wrong_header",
        "changed_axis",
        "repeat",
        "no_ink",
        "different_cell",
        "partial",
    ],
)
def test_non_target_auxiliary_number_still_needs_complete_direct_readings(fault):
    missing = (2,) if fault == "target" else (3, 4) if fault == "too_many" else (4,)
    st, fields, grid, image = _numbered(
        1, missing=missing, fault=fault if fault in ("no_ink", "prior_ambiguous") else ""
    )
    offer = dict(row="Oak", column="Size", kind="copy", value="8", token=("copy", "Oak", "Size", "8", 1))
    speech = SimpleNamespace(discontinuities=0)
    proof = recovery.expectation(st, speech, fields, offer, grid=grid, image=image)
    st, _, _, image = _numbered(2)
    assert proof.follows(st, speech, image=image)
    for seq in (3, 4):
        st, fields, grid, image = _numbered(seq, sample=3 if fault == "repeat" else seq, fault=fault)
        cell = next(c for c in grid["cells"] if (c["row"], c["col"]) == (4, 0))
        obj = next(o for o in st["objects"] if o["id"] == cell["text_ids"][0])
        if fault == "duplicate":
            cell["text_ids"] *= 2
        if fault == "old":
            st["epoch"] += 1
        if fault == "partial":
            fields.pop(("Fir", "Price"))
        if fault == "new_value":
            fields["Ash", "Price"]["text"] = "4"
        if fault == "wrong_header":
            obj["text"] = "15"
        if fault == "changed_axis":
            fields["Ash", "Size"]["column_labels"][0] = "X"
        if fault == "stale":
            obj["evidence"]["text"] = dict(seq=1, ms=100)
        if fault == "different_cell":
            obj["box"] = [10, 70, 55, 88]
        verdict = proof.check(st, speech, fields, grid, image=image)
        assert (verdict == "verified") is (fault == "ok" and seq == 4)
    assert any(row[1][0] == "" for row in proof.signature)
