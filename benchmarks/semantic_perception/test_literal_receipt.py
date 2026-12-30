"""The displayed spelling must match itself in all three publications."""

from types import SimpleNamespace

import cv2 as cv
import pytest

if __package__:
    from . import field_recovery as rec
    from .test_field_recovery import _wide
else:
    import field_recovery as rec
    from test_field_recovery import _wide


def frame(q, batch, fault=""):
    state, fields, grid, image = _wide(q, sample=batch, fault=fault)
    upper = 2 if fault == "target_alias" else 4 if fault == "omitted_alias" else 3
    cells = {(c["row"], c["col"]): c for c in grid["cells"]}
    objects = {o["id"]: o for o in state["objects"]}
    for i in {3, 4} if fault == "two_aliases" else {upper}:
        title = cells[i, 1]
        name = title["text"].upper()
        if fault == "different":
            name = "FEE"
        if fault == "changed_later" and q > 1:
            name = title["text"]
        if fault == "unicode":
            name = "FİR"
        title["text"] = objects[10 * i + 1]["text"] = name
        left, top, right, bottom = title["box"]
        image[top:bottom, left:right] = 35
        cv.putText(image, name, (left + 8, top + 21), 0, 0.5, (215, 224, 232), 1)
    if q > 1:
        index = cells[4, 0]
        index.update(text="", text_ids=[])
        state["objects"].remove(objects[40])
        for cell in fields.values():
            if cell["row"] == 4:
                cell["row_labels"][0] = ""
    if q > 2:
        if fault == "letter_pixel":
            image[104, 91, 2] ^= 1
        if fault == "number_pixel":
            image[100, 40, 1] ^= 1
        if fault == "target_label":
            objects[21]["text"] = cells[2, 1]["text"] = "Beech"
        if fault == "stale_header":
            objects[31]["evidence"] = {"text": dict(seq=1, ms=100)}
        if fault == "alternate":
            objects[31]["text"] = cells[3, 1]["text"] = "Fir"
        if fault == "unlocated":
            objects[31]["box"] = [59, 109, 121, 125]
        if fault == "extra":
            state["objects"].append(dict(objects[31], id=888))
        if fault == "expired":
            state["expires_ms"] = state["ms"] - 1
        if fault == "wrong_epoch":
            objects[31]["evidence"]["text"]["epoch"] = state["epoch"] + 1
        if fault == "moved":
            objects[31]["status"] = "moved"
        if fault == "value":
            fields["Oak", "Size"]["text"] = objects[22]["text"] = "9"
    if q == 2 and fault == "baseline_pixel":
        image[99, 129, 0] ^= 1
    return state, fields, grid, image


def start(fault):
    state, fields, grid, image = frame(1, 1, fault)
    speech = SimpleNamespace(discontinuities=0)
    offer = dict(row="Oak", column="Size", kind="copy", value="8", token=("copy", "Oak", "Size", "8", 4))
    proof = rec.expectation(state, speech, fields, offer, grid, image)
    state, _, _, image = frame(2, 2, fault)
    assert proof.follows(state, speech, image)
    return proof, speech


def test_unchanged_raw_spelling_on_an_unrelated_row_may_coexist_with_lost_index():
    proof, voice = start("")
    for q in (3, 4):
        state, fields, grid, image = frame(q, q - 1)
        reported = proof.check(state, voice, fields, grid, image)
        assert reported == ("wait" if q == 3 else "verified")
    assert fields["Ash", "Depth"]["row_labels"][0] == ""
    assert fields["Fir", "Price"]["row_labels"][-1] == "Fir"
    assert next(c for c in grid["cells"] if c["row"] == 3 and c["col"] == 1)["text"] == "FIR"


@pytest.mark.parametrize(
    "fault",
    [
        "target_alias",
        "omitted_alias",
        "two_aliases",
        "different",
        "unicode",
        "changed_later",
        "baseline_pixel",
        "number_pixel",
        "letter_pixel",
        "target_label",
        "stale_header",
        "alternate",
        "unlocated",
        "extra",
        "moved",
        "expired",
        "wrong_epoch",
        "value",
        "edge",
        "other_stream",
        "stale_grid",
        "ambiguous",
        "unknown",
        "mixed",
        "duplicate",
        "same_batch",
        "skip",
        "audio",
        "interrupted",
        "delivery",
        "time",
    ],
)
def test_no_extension_on_conflict_or_missing_proof(fault):
    proof, voice = start(fault)
    for q in (3, 5 if fault == "skip" else 4):
        state, fields, grid, image = frame(q, 2 if fault == "same_batch" else q - 1, fault)
        if q > 3 and fault == "audio":
            voice.discontinuities += 1
        result = proof.check(state, voice, fields, grid, image, delivered=fault == "delivery")
        assert result != "verified"


@pytest.mark.parametrize("when", [3, 4])
@pytest.mark.parametrize("fault", ["value", "extra", "alternate", "stale_header", "shift_clock", "moved"])
def test_failure_retires_only_the_extra_witness_permanently(when, fault):
    proof, voice = start("")
    for q in range(3, when + 3):
        state, fields, grid, image = frame(q, q - 1, fault if q == when else "")
        if q == when and fault == "shift_clock":
            for obj in state["objects"]:
                obj["evidence"]["text"]["ms"] += 1
        assert proof.check(state, voice, fields, grid, image) != "verified"


def test_normal_complete_reads_remain_available_after_an_unread_column_witness_is_lost():
    proof, voice = start("")
    state, fields, grid, image = frame(3, 2, "extra")
    assert proof.check(state, voice, fields, grid, image) != "verified"
    for q in (4, 5):
        state, fields, grid, image = _wide(q, sample=q - 1)
        result = proof.check(state, voice, fields, grid, image)
    assert result == "verified"
