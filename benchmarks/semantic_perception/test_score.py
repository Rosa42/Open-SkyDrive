"""Synthetic evaluator tests. No dependence on image models or game files."""

import json
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from score import score


def _obj(left, right, label=None, ident="a"):
    return {"box": [left, 0, right, 10], "label": label, "id": ident}


def _frame(*objects, file="A1/00001.jpg", digest="0" * 64):
    return {"file": file, "sha256": digest, "objects": list(objects)}


def _batch(*frames):
    return {"frames": list(frames)}


class ScoreTests(unittest.TestCase):
    def setUp(self):
        self.truth = _batch(_frame(_obj(0, 10, "Cup")))

    def test_augmenting_path_beats_greedy(self):
        targets = _batch(_frame(_obj(3, 13, "t", "a"), _obj(6, 16, "t", "b")))
        # Candidate 1 can hit either. Candidate 2 can only hit the first.
        result = score(targets, _batch(_frame(_obj(3, 13, "t"), _obj(0, 10, "T"))))
        self.assertEqual([d["strict"]["rank"] for d in result["details_top32"]], [2, 1])
        counts = result["top_k"]["8"]["overall"]
        self.assertEqual((counts["geometry_hits"], counts["strict_hits"]), (2, 2))

    def test_one_prediction_cannot_hit_two_and_strict_uses_its_own_matching(self):
        truth = _batch(_frame(_obj(0, 10, "cat"), _obj(10, 20, "plant", "b")))
        result = score(truth, _batch(_frame(_obj(0, 20, "PLANT"))))
        counts = result["top_k"]["32"]["overall"]
        self.assertEqual((counts["geometry_hits"], counts["strict_hits"]), (1, 1))
        self.assertIsNone(result["details_top32"][0]["strict"])
        self.assertEqual(result["details_top32"][1]["strict"]["iou"], 0.5)

    def test_casefold_only_and_unnamed(self):
        for label, expected in [(None, 0), ("", 0), ("mug", 0), ("cup ", 0), ("CUP", 1)]:
            with self.subTest(label=label):
                prediction = _obj(0, 10, label)
                if label == "":
                    del prediction["label"]
                result = score(self.truth, _batch(_frame(prediction)))
                counts = result["top_k"]["8"]["by_label"]["Cup"]
                self.assertEqual((counts["geometry_hits"], counts["strict_hits"]), (1, expected))

    def test_rank_prefixes_and_iou_cutoff(self):
        for rank in (8, 9, 16, 17, 32, 33):
            objects = [_obj(0, 21, "Cup")] * (rank - 1) + [_obj(0, 20, "cup")]
            result = score(self.truth, _batch(_frame(*objects)))
            for k, stats in result["top_k"].items():
                self.assertEqual(stats["overall"]["strict_hits"], int(rank <= int(k)))

    def test_missing_frames_in_denominator_and_unannotated_frames_ignored(self):
        truth = _batch(_frame(_obj(0, 10, "Cup")), _frame(_obj(0, 10, "cup"), file="X2/00004.jpg"))
        predicted = _batch(_frame(_obj(0, 10, "cup")), _frame(_obj(0, 10, "cup"), file="X2/00003.jpg"))
        result = score(truth, predicted)
        self.assertEqual(result["missing_frames"], ["X2/00004.jpg"])
        self.assertEqual(result["ignored_frames"], 1)
        stats = result["top_k"]["16"]
        self.assertEqual(stats["overall"]["geometry_recall"], 0.5)
        self.assertEqual(stats["overall"]["strict_recall"], 0.5)
        self.assertEqual(stats["by_scene"]["X2"]["total"], 1)
        self.assertIsNone(result["details_top32"][1]["geometry"])
        self.assertEqual(score(truth, _batch())["top_k"]["32"]["overall"]["strict_recall"], 0.0)

    def test_reject_bad_files_boxes_and_hashes(self):
        for bad in [
            _batch(_frame(file="../00001.jpg")),
            _batch(_frame(file="C:/A1/00001.jpg")),
            _batch(_frame(file="A1/00001.jpg/extra")),
            _batch(_frame(digest="g" * 64)),
            _batch(_frame(digest="1" * 64)),
            _batch(_frame(), _frame()),
            _batch(_frame(_obj(10, 10))),
            _batch(_frame(_obj(-1, 10))),
            _batch(_frame(_obj(False, 5))),
            _batch(_frame(_obj(0, float("nan")))),
            _batch(_frame(_obj(0, 1281))),
            _batch(_frame({"box": [1, 1, 2, 801]})),
            _batch(_frame({"box": [1, 2, 3]})),
        ]:
            with self.subTest(bad=bad), self.assertRaises(ValueError):
                score(self.truth, bad)
        with self.assertRaises(ValueError):
            score(_batch(_frame(_obj(0, 10, "a"), _obj(5, 15, "b"))), _batch())
        with self.assertRaises(ValueError):
            score(_batch(), _batch())

    def test_command_line(self):
        with tempfile.TemporaryDirectory() as temp:
            paths = [Path(temp) / name for name in ("gold.json", "pred.json", "report.json")]
            for path in paths[:2]:
                path.write_text(json.dumps(self.truth), encoding="utf-8-sig")
            subprocess.run([sys.executable, "-B", str(Path(__file__).with_name("score.py")), *paths], check=True)
            self.assertEqual(json.loads(paths[2].read_text(encoding="utf8")), score(self.truth, self.truth))


if __name__ == "__main__":
    unittest.main()
