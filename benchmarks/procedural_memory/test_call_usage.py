"""Recalculate the archived trials without running a Windows fixture."""

from copy import deepcopy
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

if sys.platform == "win32":
    from benchmarks.procedural_memory import call_usage as usage

ROOT = Path(__file__).parent / "results"
PAIR = ROOT / "paired_calls_v1.json"
TRIPLE = ROOT / "transfer_calls_v1.json"


@unittest.skipUnless(sys.platform == "win32", "reuse the native benchmark's Windows audit code")
class TestCallUsage(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.a, cls.b = (json.loads(p.read_bytes()) for p in (PAIR, TRIPLE))

    def test_rebuild_and_refuse_overwrite(self):
        with TemporaryDirectory() as folder:
            out = Path(folder) / "batch"
            usage.export(PAIR, TRIPLE, out)
            for name in ("summary.json", "scenarios.csv", "stages.csv"):
                self.assertEqual((out / name).read_text("utf8"), (ROOT / "call_usage_v1" / name).read_text("utf8"))
            with self.assertRaises(FileExistsError):
                usage.export(PAIR, TRIPLE, out)

    def test_overlap_zero_and_unreached(self):
        cases, stages, result = usage.analyze(self.a, self.b)
        self.assertEqual(len(cases), 408)
        self.assertEqual(len(stages), 650)
        triple = result["三段"]["11"]
        self.assertEqual(triple["程序采纳次数分布"], [0, 8, 12, 4])
        self.assertEqual(triple["规划器调用"], 144)
        self.assertEqual(triple["同时使用阶段"], 26)
        self.assertEqual(triple["至少一项阶段"], 57)
        self.assertEqual(triple["配对"]["仅程序"], {"挽回": 13, "退步": 0})
        self.assertEqual(result["三段"]["00"]["未到达"], 24)
        self.assertEqual(result["两段"]["11"]["程序采纳次数分布"], [2, 16, 12])
        for suite in result.values():
            for row in suite.values():
                self.assertEqual(row["至少一项阶段"], row["采纳程序"] + row["守卫触发阶段"] - row["同时使用阶段"])
                self.assertLessEqual(row["至少一项阶段"], row["已到达"])

    def test_reject_wrong_receipt(self):
        sample = self.b["runs"][0]["stages"][0]
        for k, v in (("plan_calls", True), ("program_adoptions", 3), ("guard_activations", -1)):
            row = deepcopy(sample)
            row["usage"][k] = v
            with self.assertRaises(ValueError):
                usage.stage(row)

    def test_reject_missing_duplicate(self):
        for rows in [self.b["runs"][:-1], self.b["runs"] + self.b["runs"][:1]]:
            with self.assertRaises(ValueError):
                usage.analyze(self.a, {**self.b, "runs": rows})
