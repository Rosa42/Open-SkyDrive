"""Public symbolic fixture only; recheck disk evidence without running any windows."""

import json
from pathlib import Path
import shutil
from tempfile import TemporaryDirectory
import unittest

from benchmarks.procedural_memory.pilot.verify_probe import verify, experiment_id

ROOT = Path(__file__).resolve().parent / "results/pm_pilot_v1/win32"
IDENTITY = "879fce1ff48eae3d6f30794182a8824fe8edc79f7723c5f73b9d3901939703f0"


class Recompute(unittest.TestCase):
    def test_complete_probe(self):
        summary = verify(ROOT, IDENTITY)
        self.assertEqual(summary["suite"], "fixture")
        self.assertEqual(summary["arms"]["calibration/A"]["planned"], 36)
        self.assertEqual([summary["arms"]["contrast/" + arm]["full"] for arm in "ABCD"], [0.5, 0.75, 0.75, 1])
        self.assertEqual(summary["contrasts"]["D-B"]["interval95_pp"], [0, 50])
        self.assertEqual(summary["contrasts"]["C-A"]["first_gain_pp"], 0)
        strata = json.loads((ROOT / "strata.json").read_bytes())
        self.assertEqual(strata["delay_sensitivity"]["D-A"]["interval95_pp"], [0, 100])
        self.assertEqual(strata["value"]["guard/mixed"]["status"], "retain")
        self.assertEqual(strata["value"]["step/mixed"]["status"], "retire")
        self.assertEqual(strata["value"]["step/stable"]["status"], "stats_only")

    def test_replay_rejects_mutations(self):
        for target in ("strata", "shadow", "source", "reward"):
            with self.subTest(target=target), TemporaryDirectory() as folder:
                p = Path(folder) / "trial"
                shutil.copytree(ROOT, p)
                if target == "strata":
                    (p / "strata.json").write_text("{}", encoding="utf8")
                elif target == "reward":
                    f = p / "batch" / "witnesses.jsonl"
                    lines = f.read_bytes().splitlines()
                    record = json.loads(lines[0])
                    record["reward"] = 0.25
                    lines[0] = json.dumps(record).encode()
                    f.write_bytes(b"\n".join(lines))
                else:
                    f = p / "probe.json"
                    data = json.loads(f.read_bytes())
                    if target == "shadow":
                        data["shadow"][0]["reward"] = 0.125
                    else:
                        data["fragments"].pop()
                    f.write_text(json.dumps(data), encoding="utf8")
                with self.assertRaises(ValueError):
                    verify(p, IDENTITY)
                with self.assertRaises(ValueError):
                    verify(p, experiment_id(p))
