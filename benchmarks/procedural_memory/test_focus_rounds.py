"""Recompute archived focus trials without launching Chromium, Freefall or a VM."""

from copy import deepcopy
from dataclasses import asdict
from hashlib import sha256
from pathlib import Path
import unittest

from benchmarks.procedural_memory import focus_rounds as experiment

BASE = experiment.HERE / "results/focus_rounds"


def checksum(path):
    return sha256(path.read_bytes().replace(b"\r\n", b"\n")).hexdigest()


class FocusArchive(unittest.TestCase):
    def verify(self, limit):
        folder = BASE / str(limit)
        first = experiment.read(folder / "first.json")
        evidence = experiment.read(folder / "evidence.json")
        data = experiment.read(folder / "comparison.json")
        self.assertEqual(data["limit"], limit)
        self.assertEqual(evidence["limit"], limit)
        self.assertEqual(evidence["first_sha256"], checksum(folder / "first.json"))
        self.assertEqual(data["evidence_sha256"], checksum(folder / "evidence.json"))
        self.assertEqual(data["inputs"], evidence["inputs"])
        for source in (
            Path(experiment.__file__),
            experiment.HERE / "focus_fixture.cjs",
            experiment.HERE.parents[1] / "scripts/procedural_memory/focus_memory.py",
        ):
            self.assertEqual(checksum(source), data["inputs"][source.name])
        rows = data["rows"]
        self.assertEqual(len(rows), 192)
        self.assertEqual(first, rows[:24])
        self.assertEqual(data["summary"], experiment.summary(rows))
        facts, bounds = experiment.validated_sources(evidence, first)
        full = experiment.freeze(facts, **bounds)
        positive = experiment.freeze([e for e in facts if e.outcome == "focused"], **bounds)
        exported = full.schemas()
        self.assertEqual(data["schemas"]["local"], [])
        self.assertEqual(data["schemas"]["shared"], [asdict(s) for s in exported.shared])
        for row in rows:
            i, arm = row["index"], row["arm"]
            self.assertEqual(row["theme"], i // 8)
            mode = experiment.MODES[i // 8][i % 8]
            self.assertEqual(row["mode"], mode)
            family = experiment.digest(b"focus-theme" + bytes.fromhex(experiment.THEMES[i // 8]))
            mem = {"F": full, "positive_only": positive, "T": exported}.get(arm)
            hint = (
                mem.prefer(family, "left" if i % 2 else "above", target_bound=True, vacant=True, ledger_clear=True)
                if mem
                else None
            )
            role = hint.role if hint else ("field" if arm in ("fixed_field", "seen_field") else "label")
            self.assertEqual((row["first"], row["proposed"]), (role, hint is not None))
            direct = mode in (role, "both")
            expected = direct or (limit > 2 and mode != "blocked")
            self.assertEqual(row["outcome"], "focused" if direct else "neither" if mode == "blocked" else "corrected")
            self.assertEqual(row["clicks"], 1 if direct else 2)
            self.assertEqual(row["score"], int(expected))
            self.assertEqual(row["within_two_inputs"], int(direct))
            self.assertEqual(row["writes"], int(expected))
            self.assertIs(row["wrong"], False)
            self.assertEqual(row["truncated"], limit == 2)
            self.assertEqual(row["steps"], row["clicks"] + row["writes"] + int(not row["truncated"]))

    def test_standard(self):
        self.verify(30)

    def test_short(self):
        self.verify(2)

    def test_target_in_first_round(self):
        first = experiment.read(BASE / "2/first.json")
        evidence = deepcopy(experiment.read(BASE / "2/evidence.json"))
        evidence["records"][0]["family"] = experiment.digest(b"focus-theme" + bytes.fromhex(experiment.THEMES[5]))
        with self.assertRaises(ValueError):
            experiment.validated_sources(evidence, first)


if __name__ == "__main__":
    unittest.main()
