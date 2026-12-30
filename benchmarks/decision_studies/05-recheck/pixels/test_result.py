"""Check case coverage and paired evidence without re-running the model."""

import json
import unittest

from probe import CASES, HERE, checksum, episode, lock, summarize


class Audit(unittest.TestCase):
    def test_saved(self):
        data = json.loads((HERE / "result.json").read_text(encoding="utf-8"))
        self.assertEqual(data["source"], lock())
        self.assertEqual(data["summary"], summarize(data["rows"]))
        self.assertCountEqual(
            [(row["layout"], row["case"]) for row in data["rows"]],
            [(layout, case) for layout in ("wide", "compact") for case in CASES],
        )
        for row in data["rows"]:
            self.assertEqual(len(row["ms"]), 4)
            self.assertTrue(all(t > 0 for t in row["ms"]))
            self.assertEqual(row["required"], row["case"] in ("reopened", "fixed_fold"))
            self.assertEqual(row["actual"], "MARY" if row["case"] in ("open_swap", "substitution") else "JANE")
            for mode, answer in row["answers"].items():
                expected = row["required"]
                if mode == "reread":
                    expected = row["case"] == "reopened"
                if mode == "assume" and row["case"].startswith("open_"):
                    expected = True
                self.assertEqual(answer, "JANE" if expected else None)

    def test_paired_streams(self):
        for layout in ("wide", "compact"):
            a, b = (episode(layout, world) for world in ("open_fold", "open_swap"))
            for (ta, im_a), (tb, im_b) in zip(a, b, strict=True):
                self.assertEqual(ta, tb)
                self.assertTrue((im_a == im_b).all())
            digest = checksum(b"".join(frame.tobytes() for _, frame in a))
            rows = json.loads((HERE / "result.json").read_text(encoding="utf-8"))["rows"]
            for row in rows:
                if row["layout"] == layout and row["case"].startswith("open_"):
                    self.assertEqual(digest, row["stream"])


if __name__ == "__main__":
    unittest.main()
