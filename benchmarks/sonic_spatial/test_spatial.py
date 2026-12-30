"""Fast deterministic tests with no inference sessions or external data."""

import unittest
import numpy as np
from stream import Stream
from regions import graph, clusters, discover, pair_iou
from tower import weights, region
from evaluate import match


class Checks(unittest.TestCase):
    def setUp(self):
        self.im = np.zeros((240, 384, 3), np.uint8)
        self.im[70:143, 50:140] = 216
        self.im[70:143, 220:310] = 216

    def test_fractional_roi_padding(self):
        w = weights([[0, 0, 32, 16]], [1, 1, 8, 0], (1, 3, 2))
        np.testing.assert_allclose(w, [[0.25, 0.5, 0.25]])
        f = {"LM": np.eye(3, dtype=np.float32).reshape(1, 3, 3)}
        z = region(f, "LM", [[0, 0, 48, 48], [48, 0, 96, 48]], [1, 1, 0, 0])
        np.testing.assert_array_equal(z, np.eye(3)[:2])
        with self.assertRaises(ValueError):
            weights([[8, 1, 8, 9]], [1, 1, 0, 0], (1, 1, 2))

    def test_one_to_one(self):
        box = {"box": [3, 4, 43, 44]}
        self.assertEqual(len(match([box, box], [box])), 1)
        self.assertEqual(match([box], []), {})
        self.assertEqual(pair_iou(box["box"], [43, 4, 80, 44])[0, 0], 0)
        self.assertEqual(clusters(np.array([[1, 0], [0, 1], [1, 0]])), [0, 1, 0])

    def test_rebuild(self):
        s = Stream()
        r = s.feed(self.im, 3, 10)
        self.assertTrue(r["objects"])
        self.assertTrue(all(o["type"] == "unknown" and o["candidate"] is None for o in r["objects"]))
        self.assertTrue(r["relations"])
        a = s.feed(self.im, 4, 40)
        self.assertFalse(a["refreshed"])
        self.assertTrue(all(o["velocity"] == [0.0, 0.0] for o in a["objects"]))
        for seq, ms, im in [(6, 48, self.im), (7, 200, self.im), (8, 208, self.im[:200])]:
            r = s.feed(im, seq, ms)
            self.assertEqual(r["reset"], "discontinuity")
            self.assertTrue(all(o["velocity"] is None for o in r["objects"]))
        for seq, ms in [(8, 209), (9, 208), (9, float("nan"))]:
            with self.assertRaises(ValueError):
                s.feed(self.im, seq, ms)
        self.assertEqual(s.feed(np.full((200, 384, 3), 255, np.uint8), 9, 220)["reset"], "cut")

    def test_flat(self):
        self.assertEqual(discover(self.im * 0), [])
        self.assertEqual(graph(np.ones((8, 8, 8)), [1, 1, 0, 0], (128, 128, 3)), [])

    def test_expiry(self):
        class Fake:
            calls = 0

            def forward(self, im):
                self.calls += 1
                return {k: np.ones((5, 8, 8), np.float32) for k in ["Slots", "LM"]}, [1, 1, 0, 0], {}

        fake = Fake()
        s = Stream(tower=fake)
        initial = s.feed(self.im, 0, 0, key=True)
        self.assertEqual(initial["vision_passes"], 1)
        self.assertGreaterEqual(len(initial["objects"]), 2)
        for i in range(1, 7):
            current = s.feed(self.im, i, i * 100)
            if i == 1:
                self.assertTrue(any(o["feature_seq"] == 0 for o in current["objects"]))
        self.assertEqual(fake.calls, 1)
        self.assertFalse(s.vectors)
        self.assertTrue(all(o["feature_seq"] is None for o in current["objects"]))


if __name__ == "__main__":
    unittest.main()
