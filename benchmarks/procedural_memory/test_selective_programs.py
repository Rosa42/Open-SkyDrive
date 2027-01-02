"""Audit the paired archive without opening any window."""

from collections import Counter
from copy import deepcopy
import json
from pathlib import Path
import sys
import unittest

if sys.platform == "win32":
    from benchmarks.procedural_memory import selective_programs as study


@unittest.skipUnless(sys.platform == "win32", "uses the existing Windows fixture validators")
class TestSelectivePrograms(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.data = json.loads((Path(__file__).parent / "results/selective_programs.json").read_bytes())

    def test_new_balanced_orders(self):
        tasks = study.manifest()
        self.assertEqual(len(tasks), 24)
        self.assertEqual(len({t.jobs for t in tasks}), 24)
        self.assertTrue({t.jobs for t in tasks}.isdisjoint(t.jobs for t in study.t.manifest()))
        for pos in range(3):
            self.assertEqual(Counter(t.jobs[pos] for t in tasks), {job: 4 for job in study.b.JOBS})

    def test_receipts(self):
        self.assertEqual(self.data["seed"], study.SEED)
        self.assertEqual(self.data["programs"], {p: list(jobs) for p, jobs in study.PROGRAMS.items()})
        self.assertEqual(study.summarize(self.data["runs"]), self.data["summary"])
        for run in self.data["runs"]:
            for r in run["stages"]:
                self.assertEqual(r["program"], r["job"] in study.PROGRAMS[run["policy"]])
                self.assertEqual(r["rules"], r["job"] in ("lookup", "label", "route", "filter"))

    def test_reject_missing_repeated_and_mismatched_evidence(self):
        runs = self.data["runs"]
        altered = deepcopy(runs)
        altered[0]["stages"][0]["usage"]["program_adoptions"] = 3
        for bad in (runs[1:], runs + [runs[0]], altered):
            with self.assertRaises(ValueError):
                study.summarize(bad)
