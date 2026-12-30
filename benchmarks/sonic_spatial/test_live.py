"""Deterministic regressions for local asynchronous state and actual worker handoff."""

from threading import Event
import unittest

import numpy as np

from live import Fusion, Latest, Live
from paced import full_units
from audit_live import observe, score


def state(seq, ms, level=0, epoch=1, pixel=1):
    obj = dict(
        id=9, position=[15, 15], bounds=[0, 0, 30, 30], velocity=None, feature_seq=None, cluster=None, candidate=None
    )
    return dict(seq=seq, ms=ms, epoch=epoch, pixel_epoch=pixel, objects=[obj], events=[], expires_ms=ms + 150), {
        9: np.full(100, level, np.float32)
    }


class Checks(unittest.TestCase):
    def setUp(self):
        self.f = Fusion()
        self.f.reset(1)
        self.a = self.f.update(*state(0, 0))
        self.features = {9: ("a", "b", 0, None)}
        self.im = np.zeros((240, 384, 3), np.uint8)
        self.im[50:114, 40:121] = 230
        self.im[50:114, 210:291] = 230

    def test_latest(self):
        inbox = Latest(5)
        inbox.offer(1)
        inbox.offer(2)
        self.assertEqual(next(iter(inbox)), 2)
        self.assertEqual(inbox.replaced, 1)
        inbox.offer(3)
        inbox.close()
        self.assertEqual(list(inbox), [])
        self.assertEqual(inbox.cancelled, 1)

    def test_old_geometry_cannot_resurrect(self):
        self.assertEqual(self.f.attach(self.a, self.features, 151), "ok")
        self.assertIsNone(self.f.publish(lambda: 151, "semantic"))
        self.f.update(*state(4, 160))
        p = self.f.publish(lambda: 170, "position")
        self.assertIsNone(p["objects"][0]["feature_seq"])
        self.assertEqual(self.f.features, {})

    def test_revalidate_and_expire(self):
        self.f.update(*state(20, 390))
        self.assertEqual(self.f.attach(self.a, self.features, 395), "ok")
        p = self.f.publish(lambda: 400, "semantic")
        self.assertEqual((p["seq"], p["objects"][0]["feature_seq"], p["expires_ms"]), (20, 0, 540))
        self.assertEqual(self.f.attach(self.a, self.features, 400), "order")
        self.assertIsNone(self.f.publish(lambda: 501, "position")["objects"][0]["feature_seq"])
        self.assertIsNone(self.f.publish(lambda: 541, "position"))

    def test_change_restore_and_reset(self):
        self.f.update(*state(1, 50, 40))
        restored = self.f.update(*state(2, 100))
        self.assertEqual(self.f.attach(self.a, self.features, 115), "identity")
        self.assertEqual(self.f.attach(restored, self.features, 601), "expired")
        self.f.update(*state(3, 145, epoch=2))
        self.assertEqual(self.f.attach(restored, self.features, 155), "epoch")
        self.f.reset(2)
        self.assertIsNone(self.f.update(*state(4, 160, epoch=2)))
        self.assertIsNone(self.f.packet)

    def test_observation_horizon(self):
        current = self.f.publish(lambda: 30, "position")
        self.f.update(*state(2, 70))
        future = self.f.publish(lambda: 80, "position")
        pixels = [dict(epoch=1, published_ms=3), dict(epoch=2, published_ms=90)]
        rows = [current, future]
        self.assertIsNone(observe(rows, pixels, 29))
        self.assertEqual(observe(rows, pixels, 79)["seq"], 0)
        self.assertEqual(observe(rows, pixels, 80)["seq"], 2)
        self.assertIsNone(observe(rows, pixels, 90))
        self.assertIsNone(observe(rows, pixels[:1], 221))
        # A candidate on a later packet must not earn credit at the earlier mark.
        future["objects"][0].update(feature_seq=0, feature_ms=0, candidate=dict(top="item", defer=False))
        scene = dict(states=rows, pixels=pixels, first_ms=0, last_ms=120)
        label = dict(file="00002.jpg", arrival_ms=70, objects=[dict(label="item", id="a", box=[0, 0, 30, 30])])
        counts = score("test", scene, [label])["counts"]
        self.assertEqual((counts["located"], counts["correct"]), (1, 0))

    def test_events_and_coordinates(self):
        pipeline = Live(None, None, lambda: 0, capacity=1)
        pipeline.feed(self.im, 1, 0)
        pipeline.feed(255 - self.im, 2, 20)
        pipeline.feed(self.im, 3, 40)
        self.assertEqual(pipeline.overflow, 1)
        self.assertEqual([x["seq"] for x in pipeline.drain()], [3])
        self.assertEqual(pipeline.drain(), [])
        row = state(0, 0)[0]
        full_units(row)
        self.assertEqual(row["objects"][0]["bounds"], [0, 0, 60, 60])

    def test_async(self):
        entered, release, ready, completed = Event(), Event(), Event(), Event()

        class Model:
            def forward(self, image):
                entered.set()
                if not release.wait(5):
                    raise TimeoutError()
                return (
                    {"Slots": np.ones((5, 8, 512), np.float32), "LM": np.ones((5, 8, 768), np.float32)},
                    [1, 1, 0, 0],
                    {},
                )

        time = [0]

        def record(channel, packet):
            if channel == "states":
                if packet["seq"] == 1:
                    ready.set()
                if packet["reason"] == "semantic":
                    completed.set()

        with Live(Model(), None, lambda: time[0], record=record, hz=1) as live:
            live.feed(self.im, 0, 0)
            self.assertTrue(entered.wait(3))
            time[0] = 70
            live.feed(self.im, 1, 70)
            self.assertTrue(ready.wait(3))
            self.assertEqual(live.latest()[1], {})
            release.set()
            self.assertTrue(completed.wait(3))
            packet, vec = live.latest()
            self.assertEqual(packet["seq"], 1)
            self.assertTrue(vec)
            self.assertEqual(packet["objects"][0]["feature_seq"], 0)
            self.assertIsNone(packet["objects"][0]["candidate"])
            time[0] = 221
            self.assertEqual(live.latest(), (None, {}))

    def test_model_failure_propagates(self):
        started = Event()

        class Broken:
            def forward(self, image):
                started.set()
                raise RuntimeError("unavailable")

        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            with Live(Broken(), None, lambda: 10) as live:
                live.feed(self.im, 0, 0)
                self.assertTrue(started.wait(3))
        with self.assertRaisesRegex(RuntimeError, "unavailable"):
            with Live(Broken(), None, lambda: 10, warm=True):
                self.fail("startup must not succeed")

    def test_warmup_is_not_a_publication(self):
        class Model:
            def forward(self, image):
                return {}, None, dict(total=11.0)

        records = []
        with Live(Model(), None, lambda: 10, record=lambda *p: records.append(p), warm=True) as live:
            self.assertEqual(live.warmup, dict(total=11.0))
            self.assertEqual(live.latest(), (None, {}))
        self.assertEqual(records, [])


if __name__ == "__main__":
    unittest.main()
