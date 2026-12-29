"""Run with python -m unittest discover -s tools from the kit root."""

import csv
from contextlib import redirect_stdout, redirect_stderr
from io import StringIO
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import study


class StudyTests(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.data = self.root / "cases.csv"
        self.record = [
            "R1",
            "result",
            "owner",
            "mechanism",
            "channel",
            "stop",
            "readback",
            "stale",
            "fixture",
            "pass",
            "run.py",
            "proof.md",
        ]
        for path in self.record[-2:]:
            (self.root / path).write_text("example", encoding="utf8")

    def write(self, headers, *samples):
        with self.data.open("w", encoding="utf-8-sig", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(headers)
            writer.writerows(samples)

    def invoke(self, *args):
        with patch("sys.argv", ["study.py", *map(str, args)]), redirect_stdout(StringIO()):
            return study.main()

    def test_init_does_not_replace_existing_work(self):
        out = self.root / "trial"
        self.assertEqual(self.invoke("init", out), 0)
        target = out / "requirements.csv"
        self.assertEqual(target.read_text(encoding="utf8").strip().split(","), study.FIELDS)
        target.write_text("protected", encoding="utf8")
        with redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stop:
            self.invoke("init", out)
        self.assertEqual(stop.exception.code, 2)
        self.assertEqual(target.read_text(encoding="utf8"), "protected")

    def test_trace_links_and_review_state(self):
        self.write(study.FIELDS, self.record)
        self.assertEqual(self.invoke("check", self.data, "--strict"), 0)
        row = self.record[:8] + ["pending", "open", "", ""]
        self.write(study.FIELDS, row)
        self.assertEqual(self.invoke("check", self.data), 0)
        self.assertEqual(self.invoke("check", self.data, "--strict"), 1)
        row = self.record.copy()
        row[9] = "fail"
        self.write(study.FIELDS, row)
        self.assertEqual(self.invoke("check", self.data), 1)

    def test_shipped_example_preserves_its_open_question(self):
        folder = study.KIT / "examples" / "parallel"
        self.assertEqual(self.invoke("check", folder / "requirements.csv"), 0)
        self.assertEqual(self.invoke("check", folder / "requirements.csv", "--strict"), 1)
        stats = study.compare(folder / "pairs.csv", 180)
        self.assertEqual(stats["candidate"]["total"], 30)
        self.assertEqual(stats["candidate"]["first_p50_ms"], stats["baseline"]["first_p50_ms"])
        self.assertLess(stats["candidate"]["end_p95_ms"], 180)
        self.assertGreater(stats["baseline"]["end_p95_ms"], 180)

    def test_init_rejects_recursive_copy(self):
        with patch.object(study, "KIT", self.root), redirect_stderr(StringIO()), self.assertRaises(SystemExit) as stop:
            self.invoke("init", self.root / "templates" / "nested")
        self.assertEqual(stop.exception.code, 2)
        self.assertFalse((self.root / "templates").exists())

    def test_reject_broken_claims(self):
        for idx, value in (
            (2, ""),
            (5, ""),
            (7, ""),
            (8, "pending"),
            (9, "success"),
            (10, "missing.py"),
            (11, "../proof.md"),
            (11, ""),
        ):
            with self.subTest(index=idx, invalid=value):
                row = self.record.copy()
                row[idx] = value
                self.write(study.FIELDS, row)
                with self.assertRaises(ValueError):
                    study.check(self.data, self.root)

    def test_paired_misses_stay_in_denominator(self):
        self.write(study.PAIRS, *[[i, 5, 20, 5, 15 if i < 28 else "MISS"] for i in range(30)])
        result = study.compare(self.data, 18)
        self.assertEqual(result["baseline"]["on_time"], 0)
        self.assertEqual(result["candidate"]["on_time"], 28)
        self.assertEqual(result["candidate"]["total"], 30)
        self.assertEqual(result["candidate"]["end_p95_ms"], "MISS")

    def test_small_samples_and_unknown_first_step(self):
        self.write(study.PAIRS, [1, 0, 12, "MISS", "MISS"])
        result = study.compare(self.data, 12)
        self.assertEqual(result["candidate"]["first_p50_ms"], "MISS")
        self.assertEqual(result["baseline"]["on_time"], 1)
        self.assertEqual(result["baseline"]["end_p95_ms"], "n<30")

    def test_invalid_samples(self):
        row = ["a", 10, 20, 10, 15]
        for samples in (
            [],
            [row, row],
            [row[:-1]],
            [["a", 10, 9, 10, 18]],
            [["a", "MISS", 7, 2, 3]],
            *[[row[:-1] + [bad]] for bad in ("", "nan", "inf", -1)],
        ):
            with self.subTest(samples=samples):
                self.write(study.PAIRS, *samples)
                with self.assertRaises(ValueError):
                    study.compare(self.data, 20)

    def test_mirrored_skill_in_full_repository(self):
        original = study.KIT.parent / "skills" / "system-trade-study"
        package = study.KIT / "skills" / "system-trade-study"

        def inventory(folder):
            return {p.relative_to(folder): p.read_text(encoding="utf8") for p in folder.rglob("*") if p.is_file()}

        files = inventory(package)
        for name in (
            "SKILL.md",
            "agents/openai.yaml",
            "references/lineage.yaml",
            "references/evidence.json",
            "references/synthesis.md",
        ):
            self.assertIn(Path(name), files)
        if (study.KIT.parent / "scripts" / "pill.py").is_file():
            self.assertEqual(files, inventory(original))


if __name__ == "__main__":
    unittest.main()
