"""Negative controls for the offline history probe. No screen, models, or actions."""

from dataclasses import replace

import pytest

from recover import Stamp, compatible, consecutive, metadata, recover
from association_actions import _Table


def window():
    return [Stamp("source", 8, 20 + i, 100.0 * i) for i in range(5)]


def test_regular_window():
    assert consecutive(window())


@pytest.mark.parametrize(
    "change",
    [
        {"stream": "another"},
        {"epoch": 9},
        {"seq": 44},
        {"ms": 100.0},
        {"ms": float("nan")},
    ],
)
def test_broken_window(change):
    samples = window()
    samples[2] = replace(samples[2], **change)
    assert not consecutive(samples)


def test_missing_frame_or_pause():
    assert not consecutive(window()[:-1])
    samples = window()
    samples[4] = replace(samples[4], ms=551)
    assert not consecutive(samples)


def test_unavailable_images_never_reach_ocr():
    assert recover(window(), [None] * 5, None) == ("missing", None)
    assert recover(window(), [None] * 4, None) == ("discontinuous", None)


def test_same_sequence_numbers_from_separate_archives_are_not_continuous(tmp_path):
    rows = []
    for i in (1, 2):
        folder = tmp_path / str(i)
        folder.mkdir()
        lines = ['{"event":"frame","epoch":1,"seq":%d,"ms":%d}' % (j, j * 100) for j in range(5)]
        (folder / "trace.jsonl").write_text("\n".join(lines), encoding="utf-8")
        rows.append(list(metadata(folder).values()))
    assert consecutive(rows[0])
    assert not consecutive(rows[0][:2] + rows[1][2:])


def test_two_complete_reads_must_refer_to_the_same_table():
    base = _Table(
        ("source", 8, "x"),
        (21, 100.0),
        True,
        ((("u", "v"), (1, 2, 8, 9)), (("p", "q"), (11, 2, 18, 9))),
        frozenset({("caption", (False, True, False, False))}),
    )
    new = replace(base, stamp=(23, 300.0))
    assert compatible(base, new)
    assert not compatible(base, base)
    assert not compatible(new, base)
    assert not compatible(base, replace(new, complete=False))
    assert not compatible(replace(base, complete=False), new)
    assert not compatible(base, replace(new, markers=frozenset()))
    assert not compatible(base, replace(new, source=("source", 9, "x")))
    assert not compatible(base, replace(new, rows=((("u", "w"), (1, 2, 8, 9)), new.rows[1])))
    assert not compatible(base, replace(new, rows=((("u", "v"), (40, 2, 47, 9)), new.rows[1])))
