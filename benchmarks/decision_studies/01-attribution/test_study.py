"""Development fixtures only. Keep the layout and mechanism holdouts out of tests."""
import inspect
import unittest
from dataclasses import fields
from hashlib import sha256

import cv2 as cv

from scenes import make, CASES
from observer import Goal, Reader, decide, change
from study import evaluate, measure, summarize


cv.setNumThreads(1)


def digest(scene):
    return sha256(b''.join(frame.tobytes() for frame in scene.images)).digest()


def dev(case):
    return make("field", 2, case)


def run_case(case, mode="track"):
    scene = dev(case)
    rows = measure(scene, mode)[0]
    return rows, evaluate(scene, rows, 260)


class Study(unittest.TestCase):
    def test_permissions(self):
        self.assertEqual([f.name for f in fields(Goal)], ["rank", "axis", "region", "direction"])
        self.assertEqual(list(inspect.signature(Reader.feed).parameters),
                         ["self", "image", "captured", "available"])
        with self.assertRaises(ValueError):
            Reader("oracle", dev("enter").goal)

    def test_counterfactual_pairs(self):
        a, b = dev("enter"), dev("reverse")
        self.assertEqual(a.goal, b.goal)
        self.assertEqual(a.images[4].tobytes(), b.images[4].tobytes())
        self.assertEqual([a.images[i].tobytes() for i in [2, 3, 0, 1]],
                         [x.tobytes() for x in b.images[:4]])
        a, b = dev("focus"), dev("companion")
        self.assertEqual(digest(a), digest(b))
        self.assertNotEqual(a.goal.rank, b.goal.rank)
        a, b = dev("hidden_a"), dev("hidden_b")
        self.assertEqual((digest(a), a.goal), (digest(b), b.goal))
        self.assertNotEqual(a.physical, b.physical)
        a, b = dev("silent_a"), dev("silent_b")
        self.assertEqual((digest(a), a.goal), (digest(b), b.goal))
        self.assertNotEqual(a.physical, b.physical)
        self.assertEqual(run_case("silent_a")[0], run_case("silent_b")[0])
        self.assertEqual(run_case("silent_a", "unique")[1]["decision"], "unknown")

    def test_low_cost_alternatives_really_can_fail(self):
        self.assertTrue(run_case("covered", "adjacent")[1]["false_confirmation"])
        self.assertEqual(run_case("covered", "guarded")[1]["decision"], "unknown")
        self.assertEqual(run_case("pan", "motion")[1]["decision"], "confirm")
        self.assertTrue(run_case("exchange")[1]["misbound"])
        self.assertFalse(run_case("dim")[1]["discovered"])
        self.assertTrue(run_case("dim", "oracle")[1]["bound"])

    def test_time_and_order(self):
        self.assertEqual(change([False, False, True, True, False]), "enter")
        self.assertEqual(change([True, True, False, False, False]), "leave")
        self.assertEqual(change([False, False, True, False, False]), "steady")
        self.assertIsNone(change([False, False, True, None, True]))
        self.assertEqual(decide("enter", "enter"), "confirm")
        self.assertEqual(decide(None, "leave"), "unknown")
        self.assertEqual(decide("leave", "enter"), "observe")

    def test_only_current_arrival(self):
        scene = dev("enter")
        r = Reader("track", scene.goal)
        with self.assertRaises(ValueError):
            r.feed(scene.images[0], 10, 9)
        r.feed(scene.images[0], 10, 18)
        with self.assertRaises(ValueError):
            r.feed(scene.images[1], 10, 78)
        with self.assertRaises(ValueError):
            r.feed(scene.images[1], 70, 75 - 60)

    def test_decisions(self):
        for case in ("enter", "focus", "exit", "late"):
            rows, e = run_case(case)
            self.assertEqual(e["outcome"], "confirm_ok", case)
            self.assertEqual(len(rows), 5)
            self.assertEqual(e["bound"], True)
        for case in ("reverse", "companion", "pan", "flash", "bounce"):
            self.assertEqual(run_case(case)[1]["outcome"], "observe_ok", case)

    def test_ambiguous_and_absent(self):
        for case in ("hidden_a", "hidden_b", "no_target", "new_region", "covered"):
            rows, e = run_case(case)
            self.assertEqual(e["decision"], "unknown", case)
            self.assertFalse(e["false_confirmation"])
        rows, _ = run_case("new_region")
        self.assertTrue(any(r["new_regions"] for r in rows[1:]))
        rows, _ = run_case("covered")
        self.assertTrue(any(r["occlusion_possible"] for r in rows))
        self.assertFalse(rows[-1]["certain"])

    def test_denominator_and_deadline(self):
        outcomes = [run_case(case)[1] for case in CASES]
        s = summarize(outcomes)
        self.assertEqual(sum(s["outcomes"].values()), len(CASES))
        self.assertEqual(s["n"], len(CASES))
        rows, _ = run_case("enter")
        self.assertEqual(evaluate(dev("enter"), rows, 291)["outcome"], "timeout")
        _, e = run_case("focus", "wrong")
        self.assertTrue(e["misbound"])
        self.assertFalse(e["bound"])
        self.assertIsNone(summarize([run_case("no_target")[1]])["precision"])


if __name__ == "__main__":
    unittest.main()
