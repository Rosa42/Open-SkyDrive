"""Re-reading an outer index after a slow input never supplies a missing address."""

from types import SimpleNamespace

import pytest

if __package__:
    from . import field_recovery as recovery
    from .test_field_transfer import field
else:
    import field_recovery as recovery
    from test_field_transfer import field


def matrix(indices, after=False):
    fields = {}
    for i, (name, letter) in enumerate(zip(("Depth", "Width", "Height"), indices)):
        for j, label in enumerate(("Birch", "Pine")):
            cell = field(label, name, "7" if after and not (i or j) else "", 5 + j)
            cell.update(col=i + 2, column_labels=[letter, name], text_ids=[1] if cell["text"] else [])
            fields[label, name] = cell
    return fields


def view(seq, index_seq):
    def text(uid, stamp, value):
        return dict(id=uid, text=value, status="tracked", evidence={"text": dict(seq=stamp, ms=stamp * 50)})

    return dict(
        stream="test",
        width=800,
        height=600,
        seq=seq,
        ms=seq * 50,
        epoch=1 if seq == 1 else 2,
        objects=[text(1, seq, "7"), text(2, index_seq, "H")],
    )


@pytest.mark.parametrize(
    "fault",
    ["none", "missing", "conflict", "stale", "repeated", "outer", "inner", "row", "edge", "drift", "later_missing"],
)
def test_new_index_needs_two_corroborating_samples_and_unchanged_labels(fault):
    before = matrix(["", "H", "I"] if fault == "edge" else ["G", "", "I"])
    offer = dict(row="Birch", column="Depth", token=("assign", "Birch", "Depth", "7", 1), kind="assign", value="7")
    speech = SimpleNamespace(discontinuities=0)
    proof = recovery.expectation(view(1, 1), speech, before, offer)
    after = matrix(["G", "X" if fault == "conflict" else "H", "I"], True)
    header = dict(header=True, row=0, col=3, text="H", ambiguous=False, text_ids=[2])
    grid = dict(header_rows=[0, 1], cells=[] if fault == "missing" else [header])
    cell = after["Pine", "Width"]
    if fault == "outer":
        after["Pine", "Height"]["column_labels"][0] = "J"
    elif fault == "inner":
        cell["column_labels"][1] = "Diameter"
    elif fault == "row":
        cell["row_labels"][0] = "5"
    elif fault == "drift":
        cell["col"] += 1
    assert proof.check(view(8, 8), speech, after, grid) == "wait"
    if fault == "later_missing":
        after = matrix(["G", "", "I"], True)
    stamp = {"stale": 1, "repeated": 8}.get(fault, 10)
    result = proof.check(view(10, stamp), speech, after, grid)
    assert result == ("verified" if fault == "none" else "wait")
