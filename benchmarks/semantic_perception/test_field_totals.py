"""Aggregate scope, explicit sheet coordinates and readback, without a model."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import field_transfer as tx
else:
    import field_transfer as tx


def table():
    result = {}
    for i, name in enumerate(("Elm", "Oak", "Total")):
        for j, (letter, column) in enumerate((("F", "Length"), ("G", "Depth"))):
            result[name, column] = dict(
                row=i + 3,
                col=j + 2,
                text=str(12 + i) if i < 2 else "",
                entry=i == 2,
                header=False,
                ambiguous=False,
                row_label=name,
                row_labels=[str(i + 18), name],
                column_label=column,
                column_labels=[letter, column],
                box=[40 * j, 30 * i, 40 * j + 40, 30 * i + 30],
                center=[40 * j + 20, 30 * i + 15],
            )
    return result


@pytest.mark.parametrize(
    "fault",
    [
        "column_title",
        "row_title",
        "no_letter",
        "inconsistent",
        "other_column",
        "wrong_row",
        "column_moved",
        "missing_index",
        "mixed_letters",
        "bad_number",
        "ambiguous",
        "missing_text",
        "wrong_total",
    ],
)
def test_reject_guessed_or_inconsistent_addresses(fault):
    fields = table()
    a, b, t = (fields[k, "Length"] for k in ("Elm", "Oak", "Total"))
    assert tx._sum_formula([b, a], t) == "=SUM(F18:F19)"
    if fault == "column_title":
        for c in (a, b, t):
            c.update(column_label="ID", column_labels=["ID"])
    elif fault == "row_title":
        for c in (a, b, t):
            c["row_labels"] = c["row_labels"][:1]
    elif fault == "no_letter":
        a["column_labels"][0] = ""
    elif fault == "inconsistent":
        t["column_labels"][0] = "G"
    elif fault == "other_column":
        t["col"] += 1
    elif fault == "wrong_row":
        t["row_labels"][0] = "31"
    elif fault == "column_moved":
        b["col"] += 1
    elif fault == "missing_index":
        b["row_labels"][0] = ""
    elif fault == "mixed_letters":
        b["column_labels"][0] = "Q"
    elif fault == "bad_number":
        a["text"] = "2,3"
    elif fault == "ambiguous":
        b["ambiguous"] = True
    elif fault == "missing_text":
        b["text"] = ""
    elif fault == "wrong_total":
        t.update(row_label="Elm", row_labels=["20", "Elm"])
    assert tx._sum_formula([a, b], t) is None


def setup_transfer(columns=("Length",), *, visible=True, explicit=True):
    ins = "Click a cell, type a number and press Enter. Use SUM. Finish after the review."
    session = tx.Transfer(ins, tx.extract(ins), lambda **event: None)
    labels = ["Elm", "Oak"] + (["Total"] if visible else [])
    request = dict(copy=list(columns), sum=list(columns) if explicit else [])
    if not explicit:
        request["sum_if_present"] = list(columns)
    session._update(request, SimpleNamespace(id=1, text="Copy measurements"), labels, list(columns))
    return session


def poll(session, fields, ended=True):
    external = [dict(text="Finish", box=[10, 10, 80, 35])]
    if ended:
        external.append(dict(text="Review ended", box=[10, 55, 140, 80]))
    rows = list(dict.fromkeys(r for r, _ in fields))
    cols = list(dict.fromkeys(c for _, c in fields))
    data = [
        dict(row_label=r, column_label=c, value=str(12 + i), confidence=0.94)
        for i, r in enumerate(("Elm", "Oak"))
        for c in cols
    ]
    with patch("freefall.perception.aligned_values.locate", return_value=data):
        return session._match(fields, rows, cols, external)


def test_explicit_missing_or_partial_total_cannot_finish():
    session = setup_transfer(visible=False)
    fields = table()
    del fields["Total", "Length"]
    assert poll(session, fields) is None
    del fields["Total", "Depth"]
    assert poll(session, fields) is None
    fields = table()
    fields["Total", "Length"]["column_labels"][0] = ""
    assert poll(session, fields) is None


def test_optional_aggregate_only_when_visible_and_latches_if_later_missing():
    session = setup_transfer(visible=False, explicit=False)
    body = {k: v for k, v in table().items() if k[0] != "Total"}
    assert poll(session, body)["kind"] == "finish"
    assert not poll(session, table(), ended=False)
    assert poll(session, table())["kind"] == "sum"
    assert not poll(session, body)


def test_explicit_subset_narrows_global_default_and_receipt_requires_readback():
    session = setup_transfer(("Length", "Depth"), explicit=False)
    session._update(
        dict(sum=["Depth"]),
        SimpleNamespace(id=3, text="Total only the depth"),
        ["Elm", "Oak", "Total"],
        ["Length", "Depth"],
    )
    fields = table()
    action = poll(session, fields)
    assert action["kind"] == "sum" and action["value"] == "=SUM(G18:G19)"
    session.receipt(action)
    assert not poll(session, fields)
    fields["Total", "Depth"].update(entry=False, text="24")
    assert not poll(session, fields)
    fields["Total", "Depth"]["text"] = "25"
    assert poll(session, fields)["kind"] == "finish"


def test_visible_body_and_destination_must_be_complete_and_verified():
    session = setup_transfer()
    fields = table()
    fields["Elm", "Length"]["text"] = "42"
    assert not poll(session, fields)
    fields = table()
    del fields["Oak", "Length"]
    assert not poll(session, fields)
    fields = table()
    fields["Sum", "Length"] = fields["Total", "Length"]
    assert not poll(session, fields)
