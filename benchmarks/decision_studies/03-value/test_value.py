"""Regression cases for the simulator, information boundary and decision accounting."""
import unittest
from dataclasses import fields, replace

from value import (A, B, CURRENT, TIMER, SHUFFLE, Config, Frame, Thumb,
                   Advice, Review, decide, inspect_roi, run, schedule, thumbnail)
from scenes import DEV, HOLD, build, render, score

CFG = Config(k=2, phase=1, radius=7, fast=20, pad=0)
KEY = (1, 0, 1, 0) * 4


def picture(d, t=0, delay=24, visible=True):
    pixels = render("E", 200, 20, [(200+d, KEY)] if visible else [])
    return Frame(t, t+8, t+delay, pixels)


class Evidence(unittest.TestCase):
    def test_cheap_threshold_and_exact_fallback(self):
        from challenge import three_band
        cfg = Config(2, 7, 0, 24, 12, 12)
        h = [Thumb(0, 14, -88, 20, ""), Thumb(40, 52, -56, 20, "")]
        self.assertFalse(schedule(CURRENT, cfg, 60, h, 0).request)
        self.assertTrue(three_band(CURRENT, cfg, 60, h, 0).request)
        self.assertFalse(three_band(CURRENT, cfg, 60, [replace(h[0], gap=-86), h[1]], 0).request)
        self.assertTrue(three_band(B, cfg, 100, h, 0).request)
        self.assertIsNone(three_band(B, cfg, 100, h, 0).window)
        self.assertFalse(three_band(CURRENT, cfg, 60, [h[-1]], 0).request)

    def test_reservations_consumed_once(self):
        from study import audit
        w = build("ramp", 2)
        tr = run(w.frames, w.key, CURRENT, CFG)
        audit(w, tr, CURRENT, CFG)
        tr.orders.append(tr.orders[0])
        with self.assertRaises(AssertionError):
            audit(w, tr, CURRENT, CFG)

    def test_observer_permissions(self):
        self.assertEqual([f.name for f in fields(Thumb)], ["capture", "available", "gap", "width", "reason"])
        self.assertNotIn("send", {f.name for f in fields(Advice)})
        self.assertEqual([f.name for f in fields(Frame)], ["capture", "cheap_at", "fine_at", "pixels"])

    def test_same_thumbnail_opposite_outcomes(self):
        a = picture(0)
        other = KEY[:-1] + (1,)
        b = replace(a, pixels=render("E", 200, 20, [(200, other)]))
        self.assertEqual(thumbnail(a, KEY), thumbnail(b, KEY))
        self.assertEqual(inspect_roi(a, KEY).state, "in")
        self.assertEqual(inspect_roi(b, KEY).state, "unknown")
        self.assertIsNone(decide([inspect_roi(b, KEY)]))
        self.assertEqual(inspect_roi(picture(0, visible=False), KEY).state, "unknown")

    def test_multiple_matches_reject_and_mirror(self):
        a = replace(picture(0), pixels=render("N", 410, 12, [(400, KEY), (460, KEY)]))
        self.assertEqual(inspect_roi(a, KEY).state, "unknown")
        a = replace(a, pixels=render("N", 410, 12, [(400, KEY)]))
        self.assertEqual(inspect_roi(a, KEY).state, "in")
        self.assertEqual(thumbnail(a, KEY).gap, 10)

    def test_availability_age_dispatch_and_deadline(self):
        read = Review(920, 996, "in", "unique")
        self.assertEqual(decide([read]), (920, 1000))
        self.assertIsNone(decide([replace(read, available=997)]))
        self.assertIsNone(decide([replace(read, capture=880)]))
        self.assertIsNone(decide([replace(read, available=900)]))
        self.assertEqual(decide([read, replace(read, capture=840, available=870)]), (840, 874))

    def test_future_delivery_cannot_change_prefix(self):
        frames = [picture(-100), picture(-4, 40), picture(1, 80)]
        frames[1] = replace(frames[1], cheap_at=130)
        x = run(frames, KEY, CURRENT, CFG)
        frames[1] = replace(picture(-110, 40), cheap_at=130)
        y = run(frames, KEY, CURRENT, CFG)
        self.assertEqual(x.orders, y.orders)
        self.assertFalse(any(o.issued < 100 for o in x.orders))

    def test_no_synthetic_or_backdated_frame(self):
        frames = [picture(-6), picture(2, 80), picture(30, 120)]
        trace = run(frames, KEY, CURRENT, CFG)
        self.assertEqual(trace.reviews[0].capture, 80)
        self.assertGreater(trace.reviews[0].capture, trace.orders[0].issued)
        self.assertEqual(trace.send, (80, 108))
        self.assertIsNone(run([picture(0), picture(90, 40)], KEY, B, CFG).send)

    def test_forecast_can_only_change_a_request(self):
        past = [Thumb(0, 6, -38, 20, ""), Thumb(40, 50, -18, 20, "")]
        self.assertTrue(schedule(B, CFG, 60, past, 0).request)
        self.assertFalse(schedule(CURRENT, CFG, 60, past, 0).request)
        self.assertEqual(schedule(B, CFG, 60, past, 0).window, (76, 116))
        for history in [past[:1], [past[0], replace(past[1], capture=80, available=91)],
                        [past[0], replace(past[1], gap=None)]]:
            now = history[-1].capture + 20
            a = schedule(B, CFG, now, history, 0)
            self.assertIsNone(a.window)
            self.assertEqual(a.request, schedule(CURRENT, CFG, now, history, 0).request)

    def test_future_is_not_used_for_lead(self):
        views = [picture(-38), picture(-18, 40)]
        x = run(views+[picture(2, 80)], KEY, B, CFG)
        y = run(views+[picture(22, 120)], KEY, B, CFG)
        self.assertEqual(x.orders[0], y.orders[0])
        self.assertNotEqual(x.send, y.send)

    def test_original_a_and_shadow_invariance(self):
        for mechanism in HOLD:
            w = build(mechanism, 0)
            base = run(w.frames, w.key, A, CFG)
            self.assertEqual([r.capture for r in base.reviews], [480])
            for arm in (TIMER, CURRENT, B, SHUFFLE):
                v = run(w.frames, w.key, arm, CFG)
                self.assertEqual(len(v.reviews), 1 + CFG.k)
                self.assertEqual(len(set(r.capture for r in v.reviews)), 1 + CFG.k)
                self.assertIn(480, [r.capture for r in v.reviews])
                if arm in (TIMER, CURRENT):
                    shadow = run(w.frames, w.key, arm, CFG, shadow=True)
                    self.assertEqual(v.orders, shadow.orders)
                    self.assertEqual(v.reviews, shadow.reviews)
                    self.assertEqual(v.send, shadow.send)

    def test_unseen_events_are_kept(self):
        w = build("veil", 0)
        self.assertTrue(w.truth)
        tr = run(w.frames, w.key, B, CFG)
        r = score(w, tr)
        self.assertTrue(r["event"])
        self.assertEqual(r["outcome"], "unknown")
        self.assertTrue(r["miss"])
        self.assertEqual(r["forecasts"], 0)
        self.assertIsNone(tr.send)

    def test_reset_and_disjoint_layouts(self):
        self.assertEqual(build("fast", 7), build("fast", 7))
        self.assertTrue(set(DEV).isdisjoint(HOLD))
        self.assertNotEqual(build("fast", 7).frames[0].pixels.axis,
                            build(DEV[0], 7).frames[0].pixels.axis)


if __name__ == "__main__":
    unittest.main()
