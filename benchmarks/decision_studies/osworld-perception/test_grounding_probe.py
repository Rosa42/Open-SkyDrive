"""Offline diagnostics. No desktop or model needed."""

import json
from pathlib import Path

import pytest

import grounding_probe as g


def item(i, file, kind="bbox", coords=(0, 0, 10, 10)):
    return dict(id=i, image_path=file, image_size=[100, 50], instruction="choose item",
                box_type=kind, box_coordinates=list(coords))


def test_select_whole_images():
    cases = [item(1, "a"), item(2, "b"), item(3, "a"), item(4, "c")]
    assert list(g.select(cases, 2)) == ["a", "c"]
    assert [c["id"] for c in g.select(cases, 2)["a"]] == [1, 3]
    assert list(g.select(cases, 2, remainder=True)) == ["b"]


def test_shape_and_refusal():
    assert g.hit(item(1, "a"), (10, 10))
    triangle = item(2, "b", "polygon", (0, 0, 10, 0, 10, 10))
    assert g.hit(triangle, (7, 3)) and not g.hit(triangle, (3, 7))
    assert not g.hit(item(3, "c"), None)
    assert not g.hit(item(3, "c", "refusal", ()), None)
    assert g.hit(item(3, "c", "refusal", ()), "refuse")
    assert not g.hit(item(3, "c", "refusal", ()), (10, 10))


def test_grid_has_same_budget_and_valid_points():
    for k in range(33):
        pts = g.grid(131, 70, k)
        assert len(set(pts)) == len(pts) == k
        assert all(0 <= x < 131 and 0 <= y < 70 for x, y in pts)


def test_only_one_complete_box():
    box = "<loc_100><loc_200><loc_300><loc_600>"
    assert g.points("layer" + box, 100, 50) == [(20, 20)]
    assert g.points(box, 100, 50) == [(20, 20)]
    assert g.points("layer" + box + "<loc_42>", 100, 50) == []
    assert g.points("layer<loc_300><loc_200><loc_100><loc_500>", 100, 50) == []
    assert g.points("layer" + box.replace("100", "1001"), 100, 50) == []
    assert g.pick(g.points("a" + box + "b" + box, 100, 50)) is None
    assert g.pick([]) is None


def test_read_only_prompt():
    class Model:
        cfg = dict(task_prompts_with_input={"a": "Find {input}"}, task_prompts_without_inputs={})

        def decode(self, features, task, max_tokens):
            assert features is token and max_tokens == 96
            return self.cfg["task_prompts_without_inputs"][task]

    token = object()
    model = Model()
    assert g.decode(model, token, "a", "search") == "Find search"
    assert not model.cfg["task_prompts_without_inputs"]
    with pytest.raises(ValueError):
        g.decode(model, token, "a", "x<loc_23>")
    with pytest.raises(KeyError):
        g.decode(model, token, "b", "x")


def test_polygons_are_never_separate_rectangles():
    square = "<poly><loc_100><loc_100><loc_300><loc_100><loc_300><loc_300><loc_100><loc_300></poly>"
    assert not g.points(square, 100, 50)
    assert g.points("icon" + square, 100, 50, polygons=True) == [(20, 10)]
    for broken in (square * 2, square[:-7], square + "<loc_2>", square.replace("<loc_100>", "", 1),
                   square.replace("300", "100"), "<poly>?</poly>"):
        assert not g.points(broken, 100, 50, polygons=True)


def test_bad_ocr_log():
    pair = [item(1, "a"), item(2, "b")]
    rows = [dict(id=c["id"], image=c["image_path"], kind="bbox", prediction=None,
                 raw=False, covered=False, success=False) for c in pair]
    assert len(g.reference(pair, rows)) == 2
    for wrong in (rows[:1], [rows[0], rows[0]], [rows[0], dict(rows[1], success=True)],
                  [rows[0], dict(rows[1], image="a")], [rows[0], dict(rows[1], prediction=[100, 2])]):
        with pytest.raises(ValueError):
            g.reference(pair, wrong)


def test_keep_refusal_separate_from_abstention():
    missing = item(1, "a", "refusal", ())
    assert g.result(missing, None) == "abstain"
    assert g.result(missing, (5, 6)) == "wrong"
    assert g.result(missing, "refuse") == "refused"
    assert g.result(item(1, "a"), "refuse") == "wrong"
    assert g.result(item(1, "a"), (3, 5)) == "correct"


def test_published_summary_matches_all_records():
    folder = Path(__file__).parent
    pilot = json.loads((folder / "pilot.json").read_bytes())
    edge = json.loads((folder / "tiles.json").read_bytes())
    assert pilot["summary"] == g.summarize(pilot["rows"])
    assert len({r["id"] for r in pilot["rows"]}) == len(pilot["rows"]) == 34
    assert pilot["reference_sha256"] == edge["reference_sha256"]
    for report in (pilot, edge):
        assert (report["index"], report["images"]) == (g.INDEX, g.IMAGES)
    for budget in ("32", "128"):
        totals = [edge[part]["budgets"][budget] for part in ("pilot", "remainder")]
        for key, expected in dict(images=251, cases=564, targets=510, raw_missing=182, ocr=68).items():
            assert sum(t[key] for t in totals) == expected
        for t in totals:
            assert t["candidates"] <= int(budget) * t["images"]
            for k in ("full", "tiles", "grid"):
                assert t[k + "_new"] <= min(t["raw_missing"], t[k])
