import unittest

from benchmarks.procedural_memory.test_pm_pilot import BATCH, BANK, CFG, CASES, fixture
from benchmarks.procedural_memory.pilot.report import build
from benchmarks.procedural_memory.pilot.strata import analyze


class Stratified(unittest.TestCase):
    def test_baseline_labels_fixed(self):
        traces, hosts = fixture()
        for i in (0, 1, 2, 3):
            hosts[i].update(reward=1, failure="none")

        def summarize():
            return analyze(build(BATCH, CFG, BANK, traces, hosts, fixture=CASES), cheap_calls=2)

        result = summarize()
        self.assertEqual([r["calibration_group"] for r in result["labels"]], ["stable", "mixed", "failed"])
        self.assertEqual(result["contrasts"]["capability/stable"]["D-B"]["rescued"], 1)
        for h in hosts[9:]:
            h.update(reward=0, failure="timing")
        self.assertEqual(summarize()["labels"], result["labels"])
        self.assertEqual(summarize()["contrasts"]["capability/stable"]["D-B"]["rescued"], 0)
        hosts.pop()
        with self.assertRaises(ValueError):
            summarize()
