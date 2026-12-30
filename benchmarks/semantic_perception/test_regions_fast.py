"""Synthetic, category-free checks for multiscale geometric proposals."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from freefall.perception.discovery import ious  # noqa: E402
from freefall.perception.regions_fast import discover  # noqa: E402
from freefall.perception.semantic import SemanticStream  # noqa: E402


class TestRegions(unittest.TestCase):
    def test_dense_small_targets_at_fixed_budget(self):
        image = np.full((800, 1280, 3), 39, np.uint8)
        targets = []
        for row in range(5):
            for col in range(6):
                y, x = 42 + 28 * row, 42 + 28 * col
                image[y : y + 12, x : x + 12, (row + col) % 3] = 181
                targets.append((x, y, x + 12, y + 12))
        candidates = discover(image)
        self.assertLessEqual(len(candidates), 32)
        boxes = np.array([o["box"] for o in candidates])
        assignment = np.array([ious(t, boxes) for t in targets])
        self.assertTrue((assignment.max(axis=1) >= 0.5).all())
        self.assertEqual(len(set(assignment.argmax(axis=1))), len(targets))
        self.assertEqual(candidates, discover(image[:, :, ::-1]))

    def test_half_open_source_boxes_and_stable_prefix(self):
        image = np.zeros((481, 913, 3), np.uint8)
        image[:70, :100] = 128
        image[240:330, 400:790] = 220
        image[-70:, -100:] = 128
        rows = discover(image)
        self.assertGreaterEqual(len(rows), 3)
        self.assertEqual(rows[:2], discover(image, limit=2))
        self.assertEqual(rows, json.loads(json.dumps(rows, allow_nan=False)))
        for r in rows:
            x, y, b, d = r["box"]
            self.assertTrue(0 <= x < b <= 913 and 0 <= y < d <= 481)
            self.assertIsNone(r["label"])
        self.assertEqual([r["quality"] for r in rows], sorted((r["quality"] for r in rows), reverse=True))

    def test_constant_noisy_and_invalid_inputs(self):
        for shape in [(1, 1, 3), (50, 100, 3), (90, 2, 3)]:
            self.assertEqual(discover(np.full(shape, 120, np.uint8)), [])
        noisy = np.random.default_rng(79).integers(0, 256, (400, 640, 3), np.uint8)
        self.assertLessEqual(len(discover(noisy, limit=7)), 7)
        for limit in (0, True, 129, 1.5):
            with self.assertRaises(ValueError):
                discover(noisy, limit=limit)
        with self.assertRaises(ValueError):
            discover(noisy[:, :, 0])

    def test_as_semantic_stream_detector(self):
        stream = SemanticStream("synthetic", detector=discover)
        image = np.zeros((300, 400, 3), np.uint8)
        image[90:130, 160:216] = 172
        first = stream.feed(image, 10)
        second = stream.feed(image.copy(), 32)
        self.assertTrue(first["objects"])
        self.assertEqual([o["id"] for o in first["objects"]], [o["id"] for o in second["objects"]])


if __name__ == "__main__":
    unittest.main()
