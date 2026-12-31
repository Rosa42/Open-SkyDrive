import pytest

import readback


def test_exact_match_and_no_duplicate_selection():
    left = dict(text="Open box", box=[0, 0, 16, 10], confidence=0.901)
    right = dict(left, box=[50, 30, 60, 40])
    assert readback.baseline("click on Open box", [left]) == (8, 5)
    assert readback.baseline("click on Open box", [left, right]) is None
    assert readback.baseline("click on Open box", [dict(left, confidence=0.89)]) is None


@pytest.mark.parametrize("raw,repeat,confidence,expected", [
    ("Export", "Export", 0.92, True), ("Export", "Export", 0.89, False),
    ("Export", "Import", 1.0, False), ("Export", "Export!", 0.95, False),
    ("Foo", "Foo", 0.99, False), ("0020", "0020", 1.0, False),
])
def test_repeated_reading(raw, repeat, confidence, expected):
    line = dict(text=raw, box=[3, 7, 20, 18], confidence=0.7)
    assert readback.confirm("Click on Export", line, (repeat, confidence)) is expected


def test_no_new_point_on_conflict():
    rows = [dict(text="Zoom", box=[20, 20, 40, 38], confidence=0.7)]
    assert readback.select("Zoom", rows, {0: ("Zoom", 0.95)}) == (30, 29)
    assert readback.select("Zoom", rows, {}) is None
    rows.append(dict(text="Zoom", box=[60, 60, 80, 78], confidence=0.8))
    assert readback.select("Zoom", rows, {0: ("Zoom", 0.95)}) is None
