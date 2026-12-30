"""Re-reading an outer index after a slow input never supplies a missing address."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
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


def _numbered(seq, *, missing=(), fault="", sample=None):
    """Full cell boxes and detached same-publication observations."""
    image = np.full((160, 320, 3), 35, np.uint8)
    fields, entries, objects = {}, [], []
    after = seq > 1
    stamp = seq if sample is None else sample
    state = dict(stream="local", width=320, height=160, epoch=2 if after else 1, seq=seq,
                 ms=seq * 100 + 300 * after, objects=objects, reset="time_gap" if seq == 2 else None)

    def add(row, col, text, drawn=None):
        l, t = col * 80, row * 32
        value = text if drawn is None else drawn
        if value:
            cv.putText(image, value, (l + 9, t + 21), 0, 0.5, (220, 211, 200), 1)
        uid = row * 10 + col
        cell = dict(row=row, col=col, header=col < 2 or row < 2, box=[l, t, l + 80, t + 32],
                    text=text, ink=bool(value), ambiguous=False, text_ids=[uid] if text else [])
        entries.append(cell)
        if text:
            source = stamp - 1 if fault == "mixed" and (row, col) == (4, 1) else stamp
            objects.append(dict(id=uid, status="observed", text=text, box=[l + 7, t + 5, l + 56, t + 24],
                                evidence={"text": dict(seq=source, ms=source * 100 + 300 * after)}))
        return cell

    for row, name in enumerate(("Oak", "Fir", "Ash"), start=2):
        number = str(row + 12)
        if fault in ("renumber", "nonconsecutive") and row == 3:
            number = "29"
        index = add(row, 0, "" if row in missing else number, number)
        header = add(row, 1, name)
        if row == 4:
            if fault in ("ambiguous", "prior_ambiguous"):
                index["ambiguous"] = True
            if fault == "drift":
                index["box"][0] += 1
            if fault == "no_ink":
                index["ink"] = False
            if fault == "foreign_id":
                index["text_ids"] = list(header["text_ids"])
            if fault == "name":
                header["text"] = "Other"
            if fault == "moved":
                objects[-1]["status"] = "moved"
            if fault == "pixel":
                image[index["box"][1], index["box"][0], 0] ^= 1
        for col, label in enumerate(("Size", "Price"), start=2):
            cell = add(row, col, "8" if after and (row, col) == (2, 2) else "")
            cell.update(row_labels=[index["text"], name], column_labels=[chr(65 + col), label],
                        entry=not cell["text"])
            fields[name, label] = cell
    grid = dict(reason="observed", ambiguous=False, header_rows=[0, 1], header_cols=[0, 1], cells=entries)
    return state, fields, grid, image


def _start_missing(fault="", *, kind="copy"):
    speech = SimpleNamespace(discontinuities=0)
    offer = dict(row="Oak", column="Size", token=(kind, "Oak", "Size", "8", 1), kind=kind, value="8")
    state, fields, grid, image = _numbered(1, fault=fault)
    proof = recovery.expectation(state, speech, fields, offer, grid=grid, image=image)
    state, _, _, image = _numbered(2, missing=(4,))
    assert proof.follows(state, speech, image=image)
    return proof, speech


def _read_missing(proof, speech, seq, *, missing=(4,), fault="", sample=None):
    state, fields, grid, image = _numbered(seq, missing=missing, fault=fault, sample=sample)
    if fault == "timeout":
        state["ms"] += 4000
    if fault == "old":
        state["epoch"] = 3
    if fault == "stamp":
        for obj in state["objects"]:
            obj["evidence"]["text"]["ms"] = 600
    result = proof.check(state, speech, fields, grid, image=None if fault == "absent" else image)
    if 4 in missing:
        assert fields["Ash", "Size"]["row_labels"][0] == ""
    return result


def test_one_unread_non_target_number_needs_two_fresh_readings_and_never_becomes_an_address():
    proof, speech = _start_missing()
    assert _read_missing(proof, speech, 3) == "wait"
    assert _read_missing(proof, speech, 4, sample=3) == "wait"
    assert _read_missing(proof, speech, 5) == "verified"


@pytest.mark.parametrize("fault", [
    "prior_ambiguous", "nonconsecutive", "drift", "renumber", "ambiguous", "no_ink", "foreign_id",
    "name", "mixed", "moved", "target", "two", "old", "timeout", "stamp", "pixel", "absent", "skip",
])
def test_one_number_exception_rejects_disagreement_unproven_identity_or_lost_continuity(fault):
    proof, speech = _start_missing(fault if fault in ("prior_ambiguous", "nonconsecutive") else "")
    missing = (2,) if fault == "target" else (3, 4) if fault == "two" else (4,)
    assert _read_missing(proof, speech, 3, missing=missing) == "wait"
    if fault != "skip":
        assert _read_missing(proof, speech, 4, missing=missing, fault=fault) != "verified"
    if fault in ("pixel", "absent", "skip", "prior_ambiguous", "nonconsecutive"):
        assert _read_missing(proof, speech, 5) == "wait"
        assert _read_missing(proof, speech, 6) == "wait"


def test_unacknowledged_baseline_or_changed_first_frame_disables_pixel_evidence():
    offer = dict(row="Oak", column="Size", token=("copy", "Oak", "Size", "8", 1), kind="copy", value="8")
    speech = SimpleNamespace(discontinuities=0)
    for use_baseline in (False, True):
        state, fields, grid, image = _numbered(1)
        proof = recovery.expectation(state, speech, fields, offer, grid=grid, image=image)
        if use_baseline:
            state, _, _, image = _numbered(2, missing=(4,), fault="pixel")
            assert proof.follows(state, speech, image=image)
        else:
            assert _read_missing(proof, speech, 2) == "wait"
        assert _read_missing(proof, speech, 3) == "wait"
        assert _read_missing(proof, speech, 4) == "wait"


def test_formula_readback_cannot_borrow_a_lost_row_number():
    state, fields, grid, image = _numbered(1)
    fields["Fir", "Size"].update(text="3", entry=False)
    fields["Ash", "Size"].update(text="5", entry=False)
    offer = dict(row="Oak", column="Size", token=("sum", "Oak", "Size", "8", 1), kind="sum", value="=SUM(C15:C16)")
    proof = recovery.expectation(state, SimpleNamespace(discontinuities=0), fields, offer, grid=grid, image=image)
    assert proof.numbers is None


def _whole(seq, *, sample=None, absent=(), fault=""):
    state, fields, grid, image = _numbered(seq, sample=sample)
    objects = state["objects"]
    stamp = objects[0]["evidence"]["text"].copy()
    entries = []
    for row, names in enumerate((("", "B", "C", "D"), ("1", "Name", "Size", "Price"))):
        for col, text in enumerate(names):
            x, y, uid = col * 80, row * 32, 10 * row + col
            entries.append(dict(row=row, col=col, box=[x, y, x + 80, y + 32], text=text, ink=bool(text),
                                header=True, text_ids=[uid] if text else [], ambiguous=False))
            if text:
                cv.putText(image, text, (x + 8, y + 22), 0, 0.5, (240, 210, 220), 1)
                objects.append(dict(id=uid, box=[x + 5, y + 5, x + 63, y + 24], text=text, status="observed",
                                    evidence=dict(text=stamp)))
    cells = entries + grid["cells"]
    source = {key: state[key] for key in ("stream", "epoch", "seq", "ms")}
    grid.update(cells=cells, box=[0, 0, 320, 160], rows=5, cols=4, source=source,
                x_edges=list(range(0, 321, 80)), y_edges=list(range(0, 161, 32)))
    for row in absent:
        header = cells[row * 4 + 1]
        del fields[header["text"], "Size"]
        del fields[header["text"], "Price"]
        objects.remove(next(o for o in objects if o["id"] == header["text_ids"][0]))
        header.update(text="", text_ids=[])
    if fault == "pixel":
        image[-1, -1, 1] ^= 1
    if fault == "edge":
        grid["x_edges"][1] += 1
    if fault == "other_stream":
        grid["source"]["stream"] = "remote"
    if fault == "stale_grid":
        grid["source"]["seq"] -= 1
    if fault == "duplicate":
        objects.append(dict(objects[0]))
    if fault == "missing_index":
        cells[3].update(text="", text_ids=[])
    if fault == "new_name":
        cells[4 * 4 + 1].update(text="New", text_ids=[41])
    if fault == "hidden_value":
        cells[4 * 4 + 2].update(text="5", text_ids=[42], ink=True, entry=False)
    if fault == "mixed":
        objects[-1]["evidence"] = dict(text=dict(seq=stamp["seq"] - 1, ms=stamp["ms"] - 100))
    if fault == "ambiguous":
        cells[-1]["ambiguous"] = True
    if fault == "no_ink":
        cells[4 * 4 + 1]["ink"] = False
    if fault == "time":
        state["ms"] += 4000
    if fault == "interrupted":
        state["reset"] = "time_gap"
    if fault == "clock":
        for obj in objects:
            obj["evidence"]["text"]["ms"] -= 1
    if fault == "unknown":
        objects.append(dict(id=555, text="!", status="observed", box=[90, 133, 120, 149],
                            evidence=dict(text=stamp)))
    return state, fields, grid, image


def _write():
    state, fields, grid, image = _whole(1)
    offer = dict(row="Oak", column="Size", kind="assign", value="8", token=("assign", "Oak", "Size", "8", 1))
    speech = SimpleNamespace(discontinuities=0)
    proof = recovery.expectation(state, speech, fields, offer, grid=grid, image=image)
    state, _, _, image = _whole(2)
    assert proof.follows(state, speech, image=image)
    return proof, speech


def _read(proof, speech, seq, **kwargs):
    state, fields, grid, image = _whole(seq, **kwargs)
    return proof.check(state, speech, fields, grid=grid, image=image)


def test_one_partial_publication_can_only_separate_two_complete_readings():
    proof, speech = _write()
    assert _read(proof, speech, 3, sample=2) == "wait"
    for seq in (4, 5, 6):
        assert _read(proof, speech, seq, sample=4, absent=(3, 4)) == "wait"
    assert _read(proof, speech, 7, sample=6) == "verified"
    assert proof.first == 2


@pytest.mark.parametrize("fault", [
    "pixel", "edge", "new_name", "hidden_value", "mixed", "ambiguous", "no_ink", "unknown",
    "interrupted", "skip", "clock", "target", "two_batches", "older", "time", "third_mixed",
    "third_pixel", "third_clock", "third_repeat", "audio", "epoch", "other_stream", "stale_grid",
    "third_other_stream", "duplicate", "missing_index",
])
def test_partial_publication_never_bridges_a_changed_or_unproven_table(fault):
    proof, speech = _write()
    assert _read(proof, speech, 3, sample=2) == "wait"
    missing = (2,) if fault == "target" else (4,)
    if fault != "skip":
        assert _read(proof, speech, 4, sample=4, absent=missing) == "wait"
    source = {"two_batches": 5, "older": 2}.get(fault, 4)
    state, fields, grid, image = _whole(5, sample=source, absent=missing, fault=fault)
    if fault == "epoch":
        state["epoch"] += 1
    if fault == "audio":
        speech.discontinuities += 1
    outcome = proof.check(state, speech, fields, grid=grid, image=image)
    if fault in ("audio", "epoch", "time"):
        assert outcome == "stale"
        return
    assert outcome == "wait"
    assert _read(proof, speech, 6, sample=4 if fault == "third_repeat" else 6,
                 fault=fault.removeprefix("third_") if fault.startswith("third_") else "") == "wait"


def _wide(seq, *, missing=None, sample=None, fault=""):
    state, fields, grid, image = _whole(seq, sample=sample, fault=fault)
    image = np.pad(image, ((0, 0), (0, 80), (0, 0)))
    grid.update(box=[0, 0, 400, 160], x_edges=list(range(0, 401, 80)), cols=5)
    if fault == "edge":
        grid["x_edges"][1] += 1
    state["width"] = 400
    for row, text in enumerate(("E", "Depth", "", "", "")):
        box = [320, 32 * row, 400, 32 * row + 32]
        cell = dict(header=row < 2, text=text, text_ids=[], row=row, col=4, box=box, ambiguous=False, ink=bool(text))
        if text:
            obj = dict(next(o for o in state["objects"] if o["id"] == row * 10 + 2))
            x, y, r, b = obj["box"]
            obj.update(id=row * 10 + 4, text=text, box=[x + 160, y, r + 160, b])
            cv.putText(image, text, (322, y + 15), 0, 0.5, (250, 230, 240), 1)
            state["objects"].append(obj)
            cell["text_ids"] = [obj["id"]]
        else:
            name = ("Oak", "Fir", "Ash")[row - 2]
            cell.update(entry=True, column_labels=["E", "Depth"], row_labels=fields[name, "Price"]["row_labels"])
            fields[name, "Depth"] = cell
        grid["cells"].append(cell)
    if missing is not None:
        lost = next(c for c in grid["cells"] if (c["row"], c["col"]) == (0, missing))
        state["objects"] = [o for o in state["objects"] if o["id"] != missing]
        lost.update(text="", text_ids=[])
        for c in fields.values():
            if c["col"] == missing:
                c["column_labels"][0] = ""
        if fault == "blank":
            lost["ink"] = False
        if fault == "not_header":
            lost["header"] = False
        if fault == "two":
            fields["Oak", "Depth"]["column_labels"][0] = ""
        if fault == "inconsistent":
            fields["Oak", "Price"]["column_labels"][0] = "D"
    return state, fields, grid, image


def _column_write():
    speech = SimpleNamespace(discontinuities=0)
    state, fields, grid, image = _wide(1)
    offer = dict(row="Oak", column="Size", kind="assign", value="8", token=("assign", "Oak", "Size", "8", 1))
    proof = recovery.expectation(state, speech, fields, offer, grid, image)
    state, _, _, image = _wide(2)
    assert proof.follows(state, speech, image)
    return proof, speech


def test_column_loss_needs_prior_whole_read_and_unchanged_table():
    proof, speech = _column_write()
    for seq in (3, 4, 5):
        state, fields, grid, image = _wide(seq, sample=2 if seq < 5 else 4, missing=3 if seq == 5 else None)
        result = proof.check(state, speech, fields, grid, image)
        assert result == ("verified" if seq == 5 else "wait")
    assert fields["Oak", "Price"]["column_labels"] == ["", "Price"]


@pytest.mark.parametrize("fault", [
    "blank", "not_header", "two", "inconsistent", "pixel", "edge", "mixed", "time", "interrupted",
    "unknown", "duplicate", "ambiguous", "skip", "other_stream", "clock", "target", "outer", "missing_first",
    "same", "not_same", "wrong_value", "not_new", "delivered", "unrelated_observation",
])
def test_column_loss_does_not_bridge_a_conflict(fault):
    proof, speech = _column_write()
    state, fields, grid, image = _wide(3, sample=2, missing=3 if fault == "missing_first" else None)
    assert proof.check(state, speech, fields, grid, image) == "wait"
    missing = 2 if fault == "target" else 4 if fault == "outer" else 3
    state, fields, grid, image = _wide(5 if fault == "skip" else 4, missing=missing,
                                       sample=2 if fault == "same" else 3, fault=fault)
    if fault == "wrong_value":
        fields["Oak", "Size"]["text"] = "9"
    if fault == "not_same":
        fields["Oak", "Size"]["column_labels"][1] = "New"
    if fault == "not_new":
        proof.first = 3
    if fault == "unrelated_observation":
        fields["Ash", "Price"]["row_labels"] = ["", "Ash"]
    assert proof.check(state, speech, fields, grid, image, delivered=fault == "delivered") != "verified"
