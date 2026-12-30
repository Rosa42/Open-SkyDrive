import unittest

from diagnostics import distinctions, loss_of_reachability
from grade import cost, outcome
from simulator import cases, run


class CounterfactualChecks(unittest.TestCase):
    def test_pairing_and_time(self):
        pairs = distinctions()
        self.assertEqual(pairs[0]["forward"], {"identical": 24})
        self.assertEqual(pairs[0]["opposite"], {"90": 24})
        self.assertEqual(pairs[1]["opposite"], {"270": 24})
        self.assertEqual(pairs[2]["opposite"], {"identical": 24})
        self.assertEqual(pairs[2]["wait"], {"90": 24})

    def test_episode_is_the_unit(self):
        c = next(cases(["reverse"]))
        a, m = run(c, "direct1"), run(c, "memory3")
        self.assertEqual(cost(m), -32)
        self.assertEqual(outcome(m), "correct")
        self.assertIsNone(loss_of_reachability(c, a))
        self.assertEqual(loss_of_reachability(c, m), (8, True))
        self.assertEqual(outcome(run(next(cases(["queued"])), "memory1")), "unverifiable")
