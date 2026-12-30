"""Never combine exceptions. A completed prior write need not block a full first read."""

from types import SimpleNamespace

import cv2 as cv
import pytest

if __package__:
    from . import field_recovery as rec
    from .test_field_recovery import _wide
else:
    import field_recovery as rec
    from test_field_recovery import _wide


_PRIOR = ("Ash", "Size")


def packet(seq, sample, missing=None, fault=""):
    state, fields, grid, image = _wide(seq, sample=sample, missing=missing, fault=fault)
    cell = fields[_PRIOR]
    x, y, r, b = cell["box"]
    cv.putText(image, "42", (x + 10, y + 22), 0, 0.5, (180, 240, 182), 1)
    cell.update(ink=True, entry=False)
    if fault != "lost_value":
        stamp = dict(seq=sample, ms=100 * sample + 300 * (sample > 1))
        text = "41" if fault == "different_value" else "42"
        cell.update(text=text, text_ids=[42])
        state["objects"].append(
            dict(id=42, box=[x + 7, y + 4, r - 5, b - 6], text=text, status="observed", evidence=dict(text=stamp))
        )
    return state, fields, grid, image


def start():
    state, fields, grid, image = packet(1, 1)
    voice = SimpleNamespace(discontinuities=0)
    offer = dict(row="Oak", column="Size", kind="copy", value="8", token=("copy", "Oak", "Size", "8", 5))
    proof = rec.expectation(
        state, voice, fields, offer, grid, image, verified_writes={_PRIOR: ("copy", *_PRIOR, "42", 4)}
    )
    assert proof.unchanged
    state, _, _, image = packet(2, 2)
    assert proof.follows(state, voice, image)
    state, _, _, image = packet(3, 2)
    assert proof.check(dict(state, objects=[]), voice, {}, image=image) == "wait"
    return proof, voice


def test_full_publication_selects_column_check_even_with_verified_prior_write():
    proof, voice = start()
    for q, stamp, missing in ((4, 2, None), (5, 2, None), (6, 4, 3)):
        state, fields, grid, image = packet(q, stamp, missing)
        answer = proof.check(state, voice, fields, grid, image)
        assert answer == ("verified" if q == 6 else "wait")
    assert proof.first == 2
    assert fields["Ash", "Price"]["column_labels"][0] == ""


@pytest.mark.parametrize(
    "fault",
    [
        "first_lost",
        "first_wrong",
        "first_mixed",
        "first_missing_index",
        "first_corner",
        "first_pixel",
        "same",
        "not_header",
        "blank",
        "two",
        "inconsistent",
        "lost_value",
        "different_value",
        "pixel",
        "edge",
        "mixed",
        "interrupted",
        "unknown",
        "duplicate",
        "ambiguous",
        "skip",
        "other_stream",
        "clock",
        "outer",
        "target",
        "delivery",
        "first_delivery",
    ],
)
def test_no_combined_omission_changed_evidence_or_missing_timing(fault):
    proof, voice = start()
    first_fault = {
        "first_lost": "lost_value",
        "first_wrong": "different_value",
        "first_mixed": "mixed",
        "first_pixel": "pixel",
        "first_corner": "unknown",
    }.get(fault, "")
    state, fields, grid, image = packet(4, 2, 3 if fault == "first_missing_index" else None, first_fault)
    assert proof.check(state, voice, fields, grid, image, delivered=fault == "first_delivery") == "wait"
    missing = {"outer": 4, "target": 2}.get(fault, 3)
    state, fields, grid, image = packet(6 if fault == "skip" else 5, 2 if fault == "same" else 4, missing, fault)
    assert proof.check(state, voice, fields, grid, image, delivered=fault == "delivery") != "verified"
