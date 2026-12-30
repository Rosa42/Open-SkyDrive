"""Planner budget tests. All observations are synthetic."""

from copy import deepcopy
import unittest

if __package__:
    from .selection import prioritize
else:
    from selection import prioritize


def item(i, text="", *, box=None, status="tracked", velocity=None, label=None):
    return {
        "id": i,
        "text": text,
        "box": box or [10 * i, 0, 10 * i + 8, 8],
        "status": status,
        "velocity": velocity or [0, 0],
        "label": label,
    }


def ids(rows):
    return [o["id"] for o in rows]


class SelectionTests(unittest.TestCase):
    def test_crowded_text_retains_motion_and_new_regions(self):
        clutter = [item(i, f"field {i}") for i in range(40)]
        objects = clutter + [
            item(40, status="moved"),
            item(41, velocity=[-0.2, 1.2]),
            item(42, status="appeared"),
            item(43, status="reappeared"),
        ]
        self.assertFalse(set(ids(objects[:20])) & {40, 41, 42, 43})
        result = prioritize(objects, "field", [])
        self.assertTrue({40, 41, 42, 43}.issubset(ids(result)))
        self.assertTrue(any(o["text"] for o in result))
        self.assertEqual(len(result), 20)

    def test_crowded_motion_keeps_relevant_control_and_parent(self):
        moving = [item(i, status="moved") for i in range(40)]
        controls = [
            item(40, "OPTION", box=[102, 12, 130, 18]),
            item(41, box=[100, 10, 132, 20]),
            item(42, box=[90, 10, 140, 22]),
        ]
        chosen = prioritize(moving + controls, "Use option.", [], 3)
        self.assertEqual(ids(chosen), [40, 0, 41])

    def test_speech_replacement_and_multilingual_labels(self):
        objects = [item(0, "Paste"), item(1, "Undo"), item(2, label="刷新")]
        self.assertEqual(ids(prioritize(objects, "Paste", ["Paste", "Undo"], 1)), [1])
        self.assertEqual(ids(prioritize(objects, "粘贴", ["现在刷新列表"], 1)), [2])
        self.assertEqual(ids(prioritize(objects, "ｐａｓｔｅ", [], 1)), [0])

    def test_spatial_coverage_independent_of_global_origin_and_scale(self):
        objects = [item(i) for i in range(30)] + [item(30, box=[4, 15, 294, 80])]
        chosen = prioritize(objects, "", [], 3)
        self.assertEqual(set(ids(chosen)), {0, 29, 30})
        shifted = deepcopy(objects)
        for o in shifted:
            o["box"] = [value * 3 + 400 for value in o["box"]]
        self.assertEqual(ids(chosen), ids(prioritize(shifted, "", [], 3)))

    def test_no_duplicate_no_mutation_and_exact_budget(self):
        objects = [
            item(0, "same", status="moved", label="same"),
            item(1, "same", status="appeared"),
            item(2, status="moved"),
            item(3),
            item(4),
        ]
        before = deepcopy(objects)
        for limit in range(8):
            selected = prioritize(objects, "same", "same", limit)
            self.assertEqual(len(selected), min(limit, len(objects)))
            self.assertEqual(len(set(ids(selected))), len(selected))
            for row in selected:
                self.assertIs(row, objects[row["id"]])
        self.assertEqual(objects, before)
        self.assertEqual(prioritize([], "", []), [])
        for limit in (-1, True, 2.5):
            with self.assertRaises(ValueError):
                prioritize(objects, "", [], limit)

    def test_tied_centers_and_untitled_controls(self):
        objects = [item(i, box=[1, 1, 20, 20]) for i in range(28)]
        self.assertEqual(ids(prioritize(objects, "", [], 6)), list(range(6)))
        self.assertEqual(ids(prioritize([item(0, "a"), item(1, "b")], "", [], 2)), [0, 1])


if __name__ == "__main__":
    unittest.main()
