"""Red first. Run from repository root with CPython -B -S."""
import dataclasses
import unittest

from online import Frame, Receipt, Policy, attribution, read, verify, GROUPS
from simulator import cases, branches, prefix, render, run, fixed, distance, movement, after_deadline


def example(kind="slider", mechanism="normal"):
    return next(c for c in cases([mechanism]) if c.kind == kind and c.d == 1 and c.gap == 5)


class Boundary(unittest.TestCase):
    def test_pixels_only(self):
        self.assertEqual([f.name for f in dataclasses.fields(Frame)],
                         ["pixels", "capture", "ready", "expires"])
        self.assertEqual([f.name for f in dataclasses.fields(Receipt)],
                         ["action", "issued", "ready"])
        for c in cases(["normal"]):
            for x in range(15):
                self.assertEqual(read(render(c, x, 0)), x)
        with self.assertRaises(ValueError):
            read(Frame((b"   ",) * 5, 0, 10, 30))

    def test_receipt_does_not_certify(self):
        c = example()
        start = render(c, 4, -20)
        old = branches(c, 4, 0)[1]
        good = Receipt(1, 0, 5)
        self.assertEqual(verify(start, good, old.frames, 300).delta, 1)
        for sent in (None, Receipt(1, 0, 90), Receipt(-1, -500, -490)):
            self.assertIsNone(verify(start, sent, old.frames, 300))
        for bad in (old.frames[:-1], old.frames[::-1], old.frames[:2] + (start,)):
            self.assertIsNone(verify(start, good, bad, 300))
        self.assertIsNone(verify(start, good, old.frames, 289))
        self.assertIsNone(verify(start, good, old.frames, 400))

    def test_evidence(self):
        for history in ([], [(1, 1)], [(1, 1)] * 4, [(-1, 0), (1, 0)], [(1, 1), (1, -1)]):
            self.assertEqual(attribution(history), "?")
        self.assertEqual(attribution([(1, 1), (-1, -1)]), "+")
        self.assertEqual(attribution([(1, -1), (-1, 1)]), "-")
        self.assertEqual(attribution([(1, 1), (-1, 1)]), "drift")
        self.assertEqual(attribution([(1, 1), (-1, -1), (0, 1)]), "?")
        self.assertEqual(attribution([(1, 1), (-1, -1), (1, 0)]), "?")
        self.assertEqual(attribution([(-1, -1)] + [(1, 1)] * 4), "?")

    def test_continuous_vs_list(self):
        s, l = example(), example("list")
        self.assertEqual(branches(s, 0, 0)[-1].end, 0)
        self.assertEqual(branches(l, 0, 0)[-1].end, 14)
        self.assertEqual(movement(0, 14), -1)
        self.assertEqual(distance(l, 0, 14), 1)
        self.assertEqual(distance(s, 0, 14), 14)
        self.assertNotEqual(read(branches(s, 4, 0)[1].frames[0]) % 1, 0)
        self.assertEqual(read(branches(l, 4, 0)[1].frames[0]) % 1, 0)

    def test_identical_prefix_real_difference(self):
        for kind in ("slider", "list"):
            a, b = example(kind), example(kind, "auto")
            self.assertEqual(prefix(a), prefix(b))
            ba, bb = branches(a, a.start, 0), branches(b, b.start, 0)
            self.assertEqual(ba[1].frames, bb[1].frames)
            self.assertEqual(len({r.end for r in ba.values()}), 3)
            self.assertEqual(len({r.end for r in bb.values()}), 1)
            for policy in GROUPS:
                self.assertEqual(run(a, policy)[0]["action"], run(b, policy)[0]["action"])

    def test_change_is_hidden_and_external_shared(self):
        c, r, e = (example(mechanism=m) for m in ("normal", "reverse", "overwrite"))
        for policy in GROUPS:
            a, b = run(c, policy), run(r, policy)
            self.assertEqual(a[:2], b[:2])
            self.assertEqual(a[2]["action"], b[2]["action"])
            self.assertEqual(a[2]["forecast"], b[2]["forecast"])
        self.assertEqual(len({v.end for v in branches(e, 6, 2).values()}), 1)

    def test_indistinguishable(self):
        for kind in ("slider", "list"):
            a, b = example(kind, "queued"), example(kind, "frozen")
            for policy in GROUPS:
                self.assertEqual(run(a, policy), run(b, policy))
                self.assertTrue(all(row["claim"] == "?" for row in run(a, policy)))
            self.assertNotEqual(after_deadline(a, [1] + [0]*11), after_deadline(b, [1] + [0]*11))

    def test_costs_closed_loop_and_replay(self):
        c = example()
        self.assertNotEqual(run(c, "memory1")[1]["before"], run(c, "direct1")[1]["before"])
        for policy, budget in GROUPS.items():
            for m in ("normal", "reverse", "auto", "frozen"):
                rows = run(example(mechanism=m), policy)
                self.assertLessEqual(len(rows), 12)
                self.assertLessEqual(sum(bool(x["action"]) for x in rows), 10)
                self.assertLessEqual(sum(x["probe"] for x in rows), budget)
                self.assertTrue(all(x["after"] == y["before"] for x, y in zip(rows, rows[1:])))
                self.assertTrue(all(x["after"] == x["ends"][x["action"] + 1] for x in rows))
            self.assertEqual(fixed(c, policy)["before"], c.start + c.d)
        self.assertTrue(run(c, "repeat")[-1]["done"])
        self.assertFalse(run(c, "wait")[-1]["done"])
        self.assertEqual(run(c, "memory1")[0]["claim"], "+")
        self.assertEqual(run(example(mechanism="auto"), "memory1")[0]["claim"], "drift")

    def test_precommitted_animation_can_fool_a_probe(self):
        a, b = example(), example(mechanism="echo")
        self.assertEqual(run(a, "memory1")[0]["claim"], run(b, "memory1")[0]["claim"])
        self.assertNotEqual(run(a, "memory1")[0]["truth"], run(b, "memory1")[0]["truth"])

    def test_forecast_only_after_own_receipt(self):
        p = Policy("memory1", 9, False)
        start = render(example(), 4, -20)
        with self.assertRaises(ValueError):
            p.choose(start, -11)
        decision = p.choose(start, 0)
        self.assertEqual(p.history, [])
        with self.assertRaises(ValueError):
            p.choose(start, 0)
        frames = branches(example(), 4, 0)[decision.action].frames
        bad = Receipt(-decision.action, 0, 5)
        self.assertIsNone(p.observe(bad, frames, 300))
        self.assertEqual(p.history, [])
