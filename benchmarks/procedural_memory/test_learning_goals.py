"""Offline checks only. All generated rewards below are test data."""

from collections import Counter
from copy import deepcopy
import csv
import unittest

from benchmarks.procedural_memory import learning_goals as goals
from benchmarks.procedural_memory import learning_scores as scoring


class LearningChecks(unittest.TestCase):
    def setUp(self):
        self.plan = scoring.load_plan()
        self.rows = [
            dict(
                id=r["task_id"],
                arm=arm,
                status="scored",
                reward={"C": 0.1, "E": 0.2, "F": 0.3, "T": 0.4}[arm],
                cleanup_ok=True,
                audit_ok=True,
                serious_error=False,
            )
            for r in self.plan
            for arm in "C" + r["second_round_order"]
        ]

    def evaluate(self):
        return scoring.summarize(self.plan, self.rows, draws=0)

    def test_split(self):
        self.assertEqual(len(self.rows), 1297)
        self.assertEqual(
            Counter(r["transfer_exclusion"] for r in self.plan), dict(none=217, pilot=30, prior_lite=2, mixed_or_os=111)
        )
        for r in self.plan:
            self.assertEqual(sorted(r["second_round_order"]), list("EFT" if r["held_out_family"] else "EF"))
            if r["held_out_family"]:
                self.assertEqual(r["held_out_family"], goals.FAMILIES[r["domain"]])
                self.assertEqual(r["transfer_exclusion"], "none")

    def test_pilot_is_excluded_from_transfer_by_identity(self):
        with (goals.HERE / "osworld_pilot.csv").open(encoding="utf-8-sig", newline="") as stream:
            pilot = list(csv.DictReader(stream))
        counts = Counter(r["domain"] for r in pilot)
        self.assertEqual(len(counts), 10)
        self.assertEqual(set(counts.values()), {3})
        for r in pilot:
            self.assertEqual(sorted(r["arm_order"]), list("ABCD"))

        excluded = [r for r in self.plan if r["transfer_exclusion"] == "pilot"]
        self.assertCountEqual(
            [(r["domain"], r["task_id"]) for r in pilot],
            [(r["domain"], r["task_id"]) for r in excluded],
        )
        self.assertFalse(any(r["held_out_family"] or "T" in r["second_round_order"] for r in excluded))

    def test_retest_drift_and_net_differ(self):
        result = self.evaluate()
        for key, expected in [("round_change", 20), ("repeat_net", 10), ("drift", 10), ("transfer_net", 20)]:
            self.assertAlmostEqual(result[key]["gain_pp"], expected)
        self.assertEqual(result["fraction_of_families_improved"], 1)

    def test_no_change_not_improvement(self):
        for row in self.rows:
            if row["arm"] == "T":
                row["reward"] = 0.2
        self.assertEqual(self.evaluate()["fraction_of_families_improved"], 0)

    def test_one_big_family_cannot_carry_transfer(self):
        large = {r["task_id"] for r in self.plan if r["held_out_family"] == "libreoffice"}
        for row in self.rows:
            if row["arm"] == "T" and row["id"] not in large:
                row["reward"] = 0.1
        out = self.evaluate()
        self.assertGreater(out["transfer_net"]["gain_pp"], 0)
        self.assertLess(out["transfer_family_mean_pp"], 0)
        self.assertAlmostEqual(out["fraction_of_families_improved"], 1 / 6)

    def test_interval_and_unknown(self):
        selected = ["x", "y"]
        scores = {(s, a): (1 if a == "T" else 0) for s in selected for a in "ET"}
        self.assertEqual(scoring.paired(selected, "T", "E", scores, 100)["paired_interval_pp"], [100, 100])
        self.rows[0].update(status="unknown", reward=None)
        out = self.evaluate()
        self.assertIsNone(out["round_change"]["gain_pp"])
        self.assertEqual(out["issues"]["unscored"], 1)

    def test_invalid_or_duplicate(self):
        for invalid in [float("nan"), True, -1, 1.01]:
            self.rows[0]["reward"] = invalid
            with self.assertRaises(ValueError):
                self.evaluate()
        self.rows[0]["reward"] = 0.1
        self.rows.append(self.rows[0])
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_missing_transfer_does_not_change_retest(self):
        self.rows.remove(next(r for r in self.rows if r["arm"] == "T"))
        out = self.evaluate()
        self.assertIsNone(out["fraction_of_families_improved"])
        self.assertIsNone(out["transfer_net"]["gain_pp"])
        self.assertAlmostEqual(out["repeat_net"]["gain_pp"], 10)
        self.assertFalse(out["complete_and_checked"])

    def test_failed_audit_and_serious_error(self):
        self.rows[0]["cleanup_ok"] = False
        self.rows[1]["serious_error"] = True
        out = self.evaluate()
        self.assertIsNone(out["round_change"]["gain_pp"])
        self.assertFalse(out["complete_and_checked"])
        self.assertEqual(out["issues"]["serious_or_unchecked"], 1)

    def test_missing_or_conflicting_proof(self):
        data = goals.load("paired.json")["training"]
        sources = {k: data[k] for k in goals.SOURCES}
        self.assertEqual(goals.induction(sources), ("checking", "valid"))
        bad = deepcopy(sources)
        bad["route"]["controls"]["guard"].pop()
        self.assertIsNone(goals.induction(bad))
        bad = deepcopy(sources)
        bad["lookup"]["sessions"][-1]["events"][-2][1] = 1
        self.assertIsNone(goals.induction(bad))
        self.assertIsNone(goals.induction({"lookup": data["lookup"]}))

    def test_archive_matches_recomputed_probe(self):
        probe = goals.fixture_probe()
        self.assertEqual(probe, goals.load("learning_goals/summary.json")["probe"])
        self.assertTrue(probe["held_out_controls_consistent"])
        self.assertFalse(probe["draft_idle_triggers"])
        self.assertFalse(probe["cold_has_evidence"])


if __name__ == "__main__":
    unittest.main()
