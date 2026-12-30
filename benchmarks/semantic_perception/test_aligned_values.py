"""Synthetic OCR rectangles only. No dependence on a captured application."""

from copy import deepcopy

import pytest

from freefall.perception.aligned_values import locate


def read(text, x, y, w=None, confidence=0.97):
    return dict(text=text, box=[x, y, x + (w or 9 * len(text)), y + 18], confidence=confidence)


def values(rows, row_labels, column_labels):
    return {(r["row_label"], r["column_label"]): r["value"] for r in locate(rows, row_labels, column_labels)}


def test_reordered_axes_nonuniform_spacing_missing_cells_and_raw_digits():
    rows = [
        read("Foam", 231, 17),
        read("Density", 81, 18),
        read("North", 6, 58),
        read("005", 115, 60, 27),
        read("-3.1", 230, 56),
        read("South", 6, 106),
        read("14", 249, 105),
        read("West", 6, 197),
        read("7", 135, 197),
        read("2,861", 222, 196),
    ]
    original = deepcopy(rows)
    amounts = values(reversed(rows), ["WEST", "South", "North"], ["Density", "Foam"])
    assert amounts == {
        ("North", "Density"): "005",
        ("North", "Foam"): "-3.1",
        ("South", "Foam"): "14",
        ("WEST", "Density"): "7",
        ("WEST", "Foam"): "2,861",
    }
    assert rows == original


def test_merged_headings_resolve_adjacent_requested_and_unrequested_fields():
    rows = [
        read("Range", 97, 20),
        read("Share Adj. Rate", 187, 20, 150, 0.92),
        read("Town", 5, 54),
        read("800", 105, 54),
        read("21", 215, 54),
        read("37", 316, 54),
    ]
    hits = locate(rows, "Town", ["Range", "share"])
    assert [r["value"] for r in hits] == ["800", "21"]
    assert hits[1]["box"] == rows[4]["box"] and 0.8 <= hits[1]["confidence"] <= 0.92
    assert values(rows, "Town", ["Adj Rate", "share"]) == {("Town", "share"): "21", ("Town", "Adj Rate"): "37"}
    assert values(rows[:4] + rows[5:], "Town", "Share") == {}


def test_transposed_chart_and_labels_on_opposite_edges():
    data = [
        read("Basin", 145, 141),
        read("Zone", 31, 142),
        read("Freight", 271, 49),
        read("44", 149, 49),
        read("22", 46, 49),
    ]
    assert values(data, ["Basin", "Zone"], "Freight") == {("Basin", "Freight"): "44", ("Zone", "Freight"): "22"}


def test_unseparated_titles_need_one_supported_segmentation():
    data = [read("WidthHeight", 82, 15, 143), read("Tile", 2, 66), read("13", 124, 66), read("001", 198, 66)]
    assert values(data, "Tile", ["Height", "Width"]) == {("Tile", "Height"): "001", ("Tile", "Width"): "13"}
    assert not locate(data[:-1], "Tile", ["Height", "Width"])
    assert not locate(data, "Tile", ["Height", "Width", "WidthH", "eight"])


def test_conflicting_cells_and_repeated_observations():
    base = [read("Depth", 104, 18), read("Panel", 7, 50), read("23", 118, 50)]
    assert values([*base, base[-1].copy()], "Panel", "Depth") == {("Panel", "Depth"): "23"}
    assert not locate([*base, read("28", 118, 50)], "Panel", "Depth")
    assert not locate([*base, read("Panel", 6, 101), read("21", 118, 101)], "Panel", "Depth")
    assert not locate([*base, read("Length", 104, 18)], "Panel", ["Depth", "Length"])


@pytest.mark.parametrize("invalid", ["", "12:08", "3 7", "item 3", "4/5", "=6", "4.1.2", "6kg", "1e3"])
def test_no_invented_digits(invalid):
    assert not locate([read("Total", 105, 10), read("Area", 7, 71), read(invalid, 107, 71)], "Area", "Total")


def test_missing_headers_captions_and_malformed_readings():
    rows = [read("Box", 19, 84), read("42", 214, 84)]
    assert not locate(rows, "Box", "Wide")
    assert not locate([*rows, read("A Wide sentence", 165, 10)], "Box", "Wide")
    assert not locate([*rows, read("Wide", 209, 10, confidence=float("nan"))], "Box", "Wide")
    assert not locate([*rows, dict(text="Wide", box=[1, 2, 3, 0])], "Box", "Wide")
    assert not locate([*rows, read("Wide", 210, 10)], [], ["Wide"])


def test_one_ambiguous_glyph_requires_two_verified_rows_and_columns():
    readings = [read("Width", 111, 12), read("Height", 247, 12)]
    names = ["Upper", "Lower", "lnner"]
    for i, text in enumerate(["Upper", "Lower", "Inner"]):
        y = 69 + 55 * i
        readings.extend([read(text, 6, y), read(str(22 + i), 118, y), read(str(44 + i), 252, y)])
    result = locate(readings, names, ["Height", "Width"])
    assert len(result) == 6
    recovered = [r for r in result if r["row_label"] == "lnner"]
    assert all(r["observed_row"] == "Inner" for r in recovered)
    assert [r["value"] for r in recovered] == ["24", "46"]
    assert max(r["confidence"] for r in recovered) < result[0]["confidence"]
    assert len(locate(readings[:-1], names, ["Height", "Width"])) == 4
    assert len(locate(readings, names, "Width")) == 2
    assert len(locate(readings, ["Upper", "lnner"], ["Height", "Width"])) == 2
    # The real spelling is also requested. Its observations cannot be copied.
    exact = locate(readings, [*names, "Inner"], ["Height", "Width"])
    assert len(exact) == 6 and all(r["row_label"] != "lnner" for r in exact)
    assert len(locate(readings, ["Upper", "Lower", "Inker"], ["Height", "Width"])) == 4


def test_joined_title_with_blank_outside_column_needs_independent_support():
    rows = [
        read("Volume", 82, 8),
        read("Panel Unused", 221, 9, 162),
        read("East", 9, 74),
        read("22", 85, 74),
        read("84", 235, 74),
        read("West", 8, 132),
        read("48", 86, 132),
        read("73", 236, 132),
    ]
    labels = ["East", "West"]
    assert values(rows, labels, ["Panel", "Volume"]) == {
        ("East", "Volume"): "22",
        ("East", "Panel"): "84",
        ("West", "Volume"): "48",
        ("West", "Panel"): "73",
    }
    assert not locate(rows, labels, "Panel")
    assert values(rows[:5], labels, ["Panel", "Volume"]) == {("East", "Volume"): "22"}
