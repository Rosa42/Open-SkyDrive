"""CPU-only synthetic checks. No UI, capture, models, or annotated inputs."""

import json
from pathlib import Path
import sys
import unittest

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from freefall.perception.association import RegionTracker  # noqa: E402


def packet(tracker, n, xs=(), values=None, *, epoch=0, time=None, width=120):
    image = np.zeros((64, width, 3), np.uint8)
    boxes = [(x, 16, x + 16, 32) for x in xs]
    for i, (x, y, r, b) in enumerate(boxes):
        image[y:b, x:r] = values[i] if values is not None else 190
    out = tracker.update(image, boxes, ms=n * 20 if time is None else time, seq=n, epoch=epoch)
    json.dumps(out, allow_nan=False)
    return out


def ids(out):
    return [t["id"] for t in out["tracks"]]


def kinds(out):
    return [event["kind"] for event in out["events"]]


class TestRegionAssociation(unittest.TestCase):
    def setUp(self):
        self.tracker = RegionTracker()

    def test_order_movement_and_sparse_events(self):
        p = packet(self.tracker, 0, [20, 80])
        self.assertTrue(p["reset"])
        self.assertEqual(kinds(p), ["appeared", "appeared"])
        a, b = ids(p)
        q = packet(self.tracker, 1, [80, 26])
        self.assertFalse(q["reset"])
        self.assertEqual(ids(q), [b, a])
        self.assertEqual(q["tracks"][1], dict(id=a, box=[26, 16, 42, 32], status="moved", index=1))
        self.assertEqual(q["events"], [dict(kind="moved", id=a)])
        self.assertEqual(kinds(packet(self.tracker, 2, [80, 32])), [])
        self.assertEqual(kinds(packet(self.tracker, 3, [80, 32])), ["stopped"])
        self.assertEqual(kinds(packet(self.tracker, 4, [80, 32])), [])

    def test_one_to_one_and_motion_prediction_after_ambiguous_merge(self):
        a, b = ids(packet(self.tracker, 0, [20, 80]))
        self.assertEqual(ids(packet(self.tracker, 1, [34, 66])), [a, b])
        merged = packet(self.tracker, 2, [50])
        self.assertEqual(merged["tracks"][0]["status"], "ambiguous")
        self.assertNotIn(ids(merged)[0], (a, b))
        self.assertEqual(kinds(merged).count("missing"), 2)
        split = packet(self.tracker, 3, [38, 62])
        self.assertEqual(ids(split), [b, a])
        self.assertEqual(kinds(split), ["reappeared", "reappeared"])

    def test_duplicate_boxes_do_not_inherit_one_label(self):
        a = ids(packet(self.tracker, 0, [20]))[0]
        q = packet(self.tracker, 1, [20, 20])
        self.assertNotIn(a, ids(q))
        self.assertEqual(len(set(ids(q))), 2)
        self.assertEqual(kinds(q).count("ambiguous"), 2)
        self.assertEqual(ids(packet(self.tracker, 2, [21])), [a])

    def test_initial_duplicates_are_not_identity_seeds(self):
        first = packet(self.tracker, 0, [25, 25])
        self.assertEqual(kinds(first), ["ambiguous", "ambiguous"])
        q = packet(self.tracker, 1, [25])
        self.assertEqual(kinds(q), ["appeared"])
        self.assertNotIn(ids(q)[0], ids(first))

    def test_nearly_coincident_timestamps_do_not_launch_track(self):
        a = ids(packet(self.tracker, 0, [24]))
        self.assertEqual(ids(packet(self.tracker, 1, [25], time=1e-320)), a)
        self.assertEqual(ids(packet(self.tracker, 2, [26])), a)

    def test_appearance_rejects_replacement_and_disambiguates_jump(self):
        a, b = ids(packet(self.tracker, 0, [20, 40], [20, 240]))
        self.assertEqual(ids(packet(self.tracker, 1, [20, 40], [240, 20])), [b, a])
        q = packet(self.tracker, 2, [20], [125])
        self.assertNotIn(ids(q)[0], (a, b))

    def test_missed_observations_expire_and_do_not_become_visible(self):
        a = ids(packet(self.tracker, 0, [30]))[0]
        missed = packet(self.tracker, 1)
        self.assertFalse(missed["tracks"])
        self.assertEqual(kinds(missed), ["missing"])
        self.assertEqual(kinds(packet(self.tracker, 2)), [])
        self.assertEqual(kinds(packet(self.tracker, 3)), ["disappeared"])
        self.assertNotEqual(ids(packet(self.tracker, 4, [30])), [a])
        packet(self.tracker, 5, time=155)
        self.assertEqual(kinds(packet(self.tracker, 6, [30], time=215)), ["disappeared", "appeared"])

    def test_boundary_changes_reset_identity_and_epoch_can_restart_clock(self):
        ids_seen = ids(packet(self.tracker, 0, [40]))
        for n, reason, opts in [
            (2, "missing_frame", {}),
            (3, "resize", {"width": 128}),
            (4, "time_gap", {"width": 128, "time": 184}),
            (0, "epoch", {"epoch": 1}),
        ]:
            q = packet(self.tracker, n, [40], **opts)
            self.assertTrue(q["reset"])
            self.assertEqual(q["reason"], reason)
            self.assertNotIn(ids(q)[0], ids_seen)
            ids_seen.extend(ids(q))
        with self.assertRaises(ValueError):
            packet(self.tracker, 5, epoch=0)

    def test_invalid_inputs_do_not_advance(self):
        prior = packet(self.tracker, 2, [30])
        for n, ms in [(2, 60), (3, 20), (3, float("nan")), (-1, 80), (True, 100)]:
            with self.assertRaises(ValueError):
                packet(self.tracker, n, time=ms)
        for box in [(0, 0, 0, 1), (-1, 0, 3, 4), (0, 0, 121, 2), (1.0, 2, 3, 4), (1, 2, 3)]:
            with self.assertRaises(ValueError):
                self.tracker.update(np.zeros((64, 120, 3), np.uint8), [box], ms=60, seq=3, epoch=0)
        self.assertEqual(ids(packet(self.tracker, 3, [30])), ids(prior))
        for gap in [float("inf"), 0, -1]:
            with self.assertRaises(ValueError):
                RegionTracker(max_gap_ms=gap)

    def test_bound_and_report_truncation(self):
        limit = self.tracker.LIMIT
        xs = list(range(0, (limit + 10) * 20, 20))
        p = packet(self.tracker, 0, xs, width=xs[-1] + 32)
        self.assertEqual(p["dropped"], 10)
        self.assertEqual(len(ids(p)), limit)
        self.assertEqual(len(set(ids(p))), limit)


if __name__ == "__main__":
    unittest.main()
