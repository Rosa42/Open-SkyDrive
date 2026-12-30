from types import SimpleNamespace
from unittest.mock import patch

import pytest
from freefall.perception import aligned_values

if __package__:
    from . import field_transfer as tx
else:
    import field_transfer as tx


INSTRUCTIONS = "Select a cell, type a number and press Enter. Use SUM. Submit after the meeting."


@pytest.mark.parametrize("fault", ["lost", "reordered", "incomplete", "new_form", "repeated", "unknown", "committed", "clean"])
def test_a_partial_rebuild_cannot_claim_all_requested_work_is_done(fault):
    external = [dict(text="Submit", box=[1, 3, 20, 22]), dict(text="Meeting ended", box=[30, 4, 81, 24])]
    a = example()
    rows, cols = ["Pine","Oak"],["Mass","Height"]
    a.fingerprint=(rows,cols)
    voice = SimpleNamespace(id=1, text="Copy height")
    if fault!="clean":
        a._update(dict(copy=["Height"]),voice,rows,cols)
    if fault=="unknown":
        a._withdraw(voice,"unknown")
    if fault=="committed":
        a.committed=True
    a._clear()
    if fault=="new_form":
        rows=["Alder","Cedar"]
    if fault=="reordered":
        rows,cols=["oak","Pine"],cols[::-1]
    if fault=="incomplete":
        rows=["Oak"]
    a.fingerprint=(rows,cols)
    a._update(dict(copy=["Mass"]),SimpleNamespace(id=2,text="Copy mass"),rows,cols)
    if fault in ("repeated","unknown"):
        a._update(dict(copy=["Height"]),SimpleNamespace(id=3,text="Copy height"),rows,cols)
    assert bool(a._finish(external,len(a.targets))) is (fault in ("clean","committed","new_form","repeated"))


@pytest.mark.parametrize(
    "rows, cols, old, can_finish",
    [
        (["Oak", "Pine", "Elm", "Total"], ["Mass", "Height"], "copy", False),
        (["Oak", "Pine", "Total"], ["Mass", "Height", "Width"], "copy", False),
        (["oak", "Elm"], ["HEIGHT", "Width"], "copy", False),
        (["Elm", "oak"], ["Width", "HEIGHT"], "unknown", False),
        (["Elm", "Pine", "Oak", "Total"], ["Mass", "Height"], "committed", True),
        (["Elm", "Pine", "Oak", "Total"], ["Mass", "Height"], "clean", True),
        (["Elm", "Total"], ["Mass", "Height"], "unknown", True),
        (["Pine", "Oak"], ["Length", "Width"], "unknown", True),
        (["Elm", "Oak"], ["Mass", "Width"], "copy", True),
    ],
)
def test_rebuilt_form_checks_old_addresses_even_when_axes_change(rows, cols, old, can_finish):
    a = example()
    a.fingerprint = (["Pine", "Oak", "Total"], ["Mass", "Height"])
    voice = SimpleNamespace(id=1, text="Copy height")
    if old != "clean":
        a._update(dict(copy=["Height"]), voice, *a.fingerprint)
    if old == "unknown":
        a._withdraw(voice, "unknown")
    a.committed = old == "committed"
    a._clear()
    a.fingerprint = (rows, cols)
    change = dict(row_label=rows[0], column_label=cols[0], value="7")
    a._update(dict(assign=[change]), SimpleNamespace(id=2, text="Enter 7"), rows, cols)
    fields = {(r, c): field(r, c, "7" if (r, c) in a.targets else "") for r in rows for c in cols}
    external = [dict(text="Submit", box=[1, 3, 20, 22]), dict(text="Meeting ended", box=[30, 4, 81, 24])]
    with patch.object(aligned_values, "locate", return_value=[]):
        offer = a._match(fields, rows, cols, external)
    assert (offer and offer["kind"]) == ("finish" if can_finish else None)


def test_only_receipt_retires_fully_rebuilt_interruption_and_keeps_unrelated_work():
    a = example()
    cols = ["Mass", "Height"]
    external = [dict(text="Submit", box=[1, 3, 20, 22]), dict(text="Meeting ended", box=[30, 4, 81, 24])]
    for i, rows in enumerate((["Elm"], ["Pine", "Oak"])):
        a.fingerprint = (rows, cols)
        a._update(dict(copy=["Height"]), SimpleNamespace(id=i, text="Copy height"), rows, cols)
        a._clear()
    rows = ["Oak", "Pine", "Ash"]
    a.fingerprint = (rows, cols)
    a._update(dict(copy=["Height"]), SimpleNamespace(id=3, text="Copy height"), rows, cols)
    finish = a._finish(external, len(a.targets))
    assert finish and len(a.interrupted) == 2
    a.receipt(finish)
    a._clear()
    rows = ["Oak", "Pine"]
    a.fingerprint = (rows, cols)
    a._update(dict(copy=["Mass"]), SimpleNamespace(id=4, text="Copy mass"), rows, cols)
    assert a._finish(external, len(a.targets))
    a._clear()
    a.fingerprint = (["Elm"], cols)
    a._update(dict(copy=["Mass"]), SimpleNamespace(id=5, text="Copy mass"), *a.fingerprint)
    assert a._finish(external, len(a.targets)) is None


@pytest.mark.parametrize(
    "value", ["", '=RUN("a")', "=sum(D2:D6)", "2;3", "=SUM(C2:D3)", "2(3)", "1\n2", "1e4", "$4", "=SUM(B0:B4)"]
)
def test_no_unverified_formula(value):
    assert not tx.safe_number(value)


def field(row, col, amount, number=4):
    return dict(
        row=number,
        col=1,
        row_label=row,
        column_label=col,
        entry=not amount,
        ambiguous=False,
        text=amount,
        box=[12, 100, 40, 120],
        center=[26, 110],
        header=False,
        row_labels=[str(number), row],
        column_labels=["D", col],
    )


def example():
    action = tx.extract(INSTRUCTIONS)
    assert action["sums"] and action["finish"] == ("Submit", "meeting")
    return tx.Transfer(INSTRUCTIONS, action, lambda **k: None)


@pytest.mark.parametrize("denial", ["leave Depth alone for now", "do not change Depth", "not Depth"])
def test_scoped_denial_revokes_older_column_requests(denial):
    a = example()
    rows, cols = ["Elm", "Oak"], ["Width", "Depth", "Height"]
    a._update(dict(copy=cols, sum=cols), SimpleNamespace(id=1, text="Copy and sum all"), rows, cols)
    a._update(dict(copy=["Width"]), SimpleNamespace(id=2, text="Copy Width, " + denial), rows, cols)
    assert {c for _, c in a.targets} == {"Width", "Height"}
    assert set(a.sums) == {"Width", "Height"}


def test_prohibition_on_aggregate_does_not_clear_copy_or_dispatched_receipt():
    a = example()
    rows, cols = ["Elm"], ["Width", "Depth"]
    a._update(dict(copy=cols, sum=cols), SimpleNamespace(id=1, text="Copy and sum all"), rows, cols)
    a.sent.add(("copy", "Elm", "Width", "23", 1))
    a._update(dict(copy=["Width"]), SimpleNamespace(id=2, text="Copy Width. Don't sum Depth."), rows, cols)
    assert set(a.sums) == {"Width"}
    assert set(a.targets) == {("Elm", "Width"), ("Elm", "Depth")}
    a._update(None, SimpleNamespace(id=3, text="Cancel everything"), rows, cols)
    assert not a.targets and not a.sums and a.sent == {("copy", "Elm", "Width", "23", 1)}


def test_permission_and_empty_areas():
    assert not tx.extract("Do not select a cell, type a number and press Enter.")
    assert not tx.extract("Select a cell and review.")
    assert not tx.extract("Select a cell and type a number.")
    assert not tx.get_fields(dict(reason="no_grid"))
    assert not tx.get_fields(dict(reason="observed", ambiguous=True))
    item = field("Oak", "Width", "")
    grid = dict(reason="observed", ambiguous=False, header_rows=[0], header_cols=[0], cells=[item])
    assert tx.get_fields(grid) == {("Oak", "Width"): item}
    grid["cells"].append(dict(item))
    assert not tx.get_fields(grid)


def test_named_amendment_has_priority_and_needs_readback():
    a = example()
    voice = SimpleNamespace(id=1, text="Copy width for every section")
    rows = ["Elm", "Oak"]
    cols = ["Width", "Depth"]
    fields = {(r, c): field(r, c, "" if c == "Width" else "20") for r in rows for c in cols}
    a._update(dict(copy=["Width"]), voice, rows, cols)
    a._update(
        dict(assign=[dict(row_label="Oak", column_label="Depth", value="30")]),
        SimpleNamespace(id=2, text="Change depth of Oak to thirty"),
        rows,
        cols,
    )
    data = [dict(row_label=r, column_label="Width", value=v, confidence=0.95) for r, v in [("Oak", "3"), ("Elm", "5")]]
    external = [dict(text="Submit", box=[1, 3, 20, 22]), dict(text="Meeting ended", box=[30, 4, 81, 24])]

    def poll():
        return a._match(fields, rows, cols, external)

    with patch.object(aligned_values, "locate", return_value=data):
        first = poll()
        assert first["kind"] == "assign" and first["value"] == "30" and first["row"] == "Oak"
        a.receipt(first)
        second = poll()
        assert second["row"] == "Elm" and second["value"] == "5"
        a.receipt(second)
        third = poll()
        assert third["row"] == "Oak" and third["value"] == "3"
        a.receipt(third)
        assert not poll()
        assert not a.verified
        for item in (first, second, third):
            fields[item["row"], item["column"]].update(text=item["value"], entry=False)
        finish = poll()
        assert finish["kind"] == "finish" and finish["status"] == "Meeting ended"
        assert finish["utterance"] == "Submit after the meeting" and finish["count"] == 3

        def choose(prompt, menu):
            assert "Submit after the meeting" in prompt and "Meeting ended" in prompt
            assert "3" in prompt and "Submit" in menu["apply"] and "meeting" in menu["wait"]
            return SimpleNamespace(choice="wait", needs_review=False, confidence=0.92, route="mock", latency_ms=0)

        assert tx.choose(SimpleNamespace(choose=choose), a.plan, finish)["selection"] == "wait"
        external.append(dict(text="Meeting in progress", box=[30, 31, 81, 54]))
        assert not poll()
        external.pop()
        assert len(a.verified) == 3 and fields["Elm", "Depth"]["text"] == "20"
        external.pop()
        assert not poll()


def test_copy_requires_single_observation_never_overwrites_existing_field():
    a = example()
    rows, cols = ["Tree"], ["Mass"]
    dest = field("Tree", "Mass", "")
    fields = {("Tree", "Mass"): dest}
    value = dict(row_label="Tree", column_label="Mass", value="78", confidence=0.97)
    a._update(dict(copy=["Mass"]), SimpleNamespace(id=1, text="Copy all mass entries"), rows, cols)
    for invalid in ([], [value, value], [dict(value, confidence=0.5)], [dict(value, value="=1+2")]):
        with patch.object(aligned_values, "locate", return_value=invalid):
            assert not a._match(fields, rows, cols, [])
    with patch.object(aligned_values, "locate", return_value=[value]):
        assert a._match(fields, rows, cols, [])["value"] == "78"
        dest.update(text="24", entry=False)
        assert not a._match(fields, rows, cols, [])


def test_formula_only_uses_explicit_contiguous_sheet_indices():
    cells = [field("One", "Length", "51", 3), field("Two", "Length", "60", 4)]
    total = field("Total", "Length", "", 5)
    assert tx._sum_formula(cells, total) == "=SUM(D3:D4)"
    assert tx.safe_number(tx._sum_formula(cells, total))
    cells[1]["text"] = ""
    assert not tx._sum_formula(cells, total)
    cells[1].update(text="60", row_labels=["6", "Two"])
    assert not tx._sum_formula(cells, total)
    assert not tx._sum_formula(cells[:1], total)


def test_ranked_single_edit_requires_complete_unique_unmodified_subset_and_latches_receipt():
    a = example()
    rows, cols = ["Alder", "Oak", "Fir"], ["Mass", "Cost"]
    fields = {(r, c): field(r, c, "" if c == "Mass" else "80") for r in rows for c in cols}
    spec = dict(rank_by="Mass", extreme="max", column="Cost", delta=15, unchanged_only=True)
    a._update(dict(ranked=spec), SimpleNamespace(id=3, text="Confirmed"), rows, cols)
    data = [dict(row_label=r, column_label="Mass", confidence=0.93, value=str(v)) for r, v in zip(rows, [110, 87, 87])]
    a._remember(fields)
    with patch.object(aligned_values, "locate", return_value=data):
        assert not a._match(fields, rows, cols, [])
        a._remember(fields)
        fields["Alder", "Cost"]["text"] = ""
        assert not a._match(fields, rows, cols, [])
        fields["Alder", "Cost"]["text"] = "125"
        assert not a._match(fields, rows, cols, [])  # tie among unchanged rows
        data[-1]["value"] = "85"
        assert not a._match(fields, rows[:-1], cols, [])
        data[-1]["confidence"] = 0.1
        assert not a._match(fields, rows, cols, [])
        data[-1]["confidence"] = 0.93
        first = a._match(fields, list(reversed(rows)), cols, [])
        assert first["row"] == "Oak" and first["kind"] == "adjust" and first["value"] == "95"
        a.receipt(first)
        assert not a._match(fields, rows, cols, [])
        fields["Oak", "Cost"]["text"] = "95"
        assert not a._match(fields, rows, cols, []) and first["token"] in a.verified
        assert fields["Fir", "Cost"]["text"] == "80"


@pytest.mark.parametrize("change", ["same", "case", "different"])
def test_own_write_cannot_be_relearned_as_an_original_after_a_gap(change):
    a = example()
    rows, cols = ["Alder", "Oak"], ["Mass", "Cost"]
    fields = {(r, c): field(r, c, "" if c == "Mass" else "80") for r in rows for c in cols}
    a._update(
        dict(assign=[dict(row_label="Oak", column_label="Cost", value="3500")]),
        SimpleNamespace(id=1, text="Set Oak cost to 3500"),
        rows, cols,
    )
    first = a._match(fields, rows, cols, [])
    a.receipt(first)
    fields["Oak", "Cost"]["text"] = "3,500"
    assert not a._match(fields, rows, cols, []) and first["token"] in a.verified
    a._clear()
    assert not a.sent and not a.written and not a.verified
    if change == "case":
        rows[-1] = "oak"
        for col in cols:
            fields["oak", col] = dict(fields.pop(("Oak", col)), row_label="oak")
    if change == "different":
        fields["Oak", "Cost"]["text"] = "70"
    a._remember(fields)
    a._remember(fields)
    spec = dict(rank_by="Mass", extreme="max", column="Cost", delta=15, unchanged_only=True)
    a._update(dict(ranked=spec), SimpleNamespace(id=2, text="Confirmed"), rows, cols)
    data = [dict(row_label=r, column_label="Mass", confidence=0.96, value=str(30 + i)) for i, r in enumerate(rows)]
    with patch.object(aligned_values, "locate", return_value=data):
        offer = a._match(fields, rows, cols, [])
    if change == "different":
        assert offer and offer["value"] == "85"
    else:
        assert not offer
        a.targets[rows[0], "Mass"] = ("copy", SimpleNamespace(id=3, text="Copy mass"), None)
        external = [dict(text="Submit", box=[1, 3, 20, 22]), dict(text="Meeting ended", box=[30, 4, 81, 24])]
        assert not a._finish(external, 1)
        a.targets[rows[-1], "Cost"] = ("assign", SimpleNamespace(id=4, text="Reconfirm"), "3500")
        assert a._finish(external, 2)["kind"] == "finish"


def test_refresh_needs_new_authorization_and_prior_readback():
    a = example()
    rows, cols = ["Elm"], ["Height"]
    dest = field("Elm", "Height", "")
    fields = {("Elm", "Height"): dest}
    value = dict(row_label="Elm", column_label="Height", value="7", confidence=0.96)

    def request(uid):
        a._update(dict(copy=cols), SimpleNamespace(id=uid, text="Copy the latest height"), rows, cols)

    with patch.object(aligned_values, "locate", return_value=[value]):
        request(1)
        offer = a._match(fields, rows, cols, [])
        a.receipt(offer)
        dest.update(entry=False, text="7")
        value["value"] = "8"
        assert not a._match(fields, rows, cols, [])
        value["value"] = "7"
        assert not a._match(fields, rows, cols, [])
        assert offer["token"] in a.verified
        value["value"] = "8"
        assert not a._match(fields, rows, cols, [])
        request(2)
        dest["text"] = "10"
        assert not a._match(fields, rows, cols, [])
        dest["text"] = "7"
        fix = a._match(fields, rows, cols, [])
        assert fix["kind"] == "refresh" and fix["value"] == "8"
        a.receipt(fix)
        assert not a._match(fields, rows, cols, [])


@pytest.mark.parametrize("probe", [False, True])
@pytest.mark.parametrize(
    "mode, expected",
    [
        ("explicit", "Width"), ("implicit", "Depth"), ("absent", "Depth"),
        ("missing", "Depth"), ("conflicting", "Depth"), ("incomplete", "Depth"),
        ("unrequested", "Depth"), ("later", "Depth"), ("veto", "Depth"),
        ("partial", "Depth"), ("ambiguous", "Depth"), ("amendment", "Height"),
    ],
)
def test_recent_calculation_gives_priority_only_to_existing_inputs(mode, expected, probe):
    t = example()
    rows = ["Fir", "Ash"] + ([] if mode == "absent" else ["Total"])
    cols = ["Width", "Depth", "Height"]
    fields = {(r, c): field(r, c, "", i + 2) for i, r in enumerate(rows) for c in cols}

    def hear(i, text, **result):
        t._update(result, SimpleNamespace(id=i, text=text), rows, cols)

    if mode != "unrequested":
        hear(1, "Copy width", copy=["Width"])
    hear(2, "Copy depth", copy=["Depth"])
    if mode == "implicit":
        hear(3, "Copy depth", copy=["Depth"], sum_if_present=["Width"])
    else:
        hear(3, "Sum width", sum=["Width"])
    if mode == "veto":
        hear(4, "Copy depth. Do not sum width.", copy=["Depth"])
        assert not t.sums
    elif mode == "later":
        hear(4, "Copy depth", copy=["Depth"])
    elif mode == "amendment":
        hear(4, "Set ash height to nine", assign=[dict(row_label="Ash", column_label="Height", value="9")])
    elif mode == "partial":
        rows = rows[1:]
        fields = {k: v for k, v in fields.items() if k[0] in rows}
    elif mode == "ambiguous":
        rows.append("Grand total")
    elif mode == "incomplete":
        fields.pop(("Ash", "Width"))
    data = [
        dict(row_label=r, column_label=c, value="4", confidence=0.95)
        for r in rows if r in ("Fir", "Ash") for c in cols
        if mode != "missing" or c != "Width"
    ]
    if mode == "conflicting":
        data.extend(dict(x, value="5") for x in list(data) if x["column_label"] == "Width")
    with patch.object(aligned_values, "locate", return_value=data):
        offer = t._match(fields, rows, cols, [], probe=probe)
    if probe and mode == "amendment":
        assert offer is None
        return
    assert offer["column"] == expected
    if expected == "Width":
        assert offer["voice"] == 1 and offer["utterance"] == "Copy width"
    if mode == "unrequested":
        assert ("Fir", "Width") not in t.targets
    assert not t.sent and not t.verified
