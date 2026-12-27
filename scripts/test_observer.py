"""Offline tests. Neither monitor a desktop nor emit any input."""

from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import threading
import time
from unittest import TestCase, main
from unittest.mock import Mock, patch

from PIL import Image, ImageDraw

import local_guides as guides
from local_llama import LocalError
from observer.samples import Store
from observer.service import Reading, Observer
from observer.state import Frame, Edge, classify
from observer.vision import Model, stop_glyph
from observer.windows import visible_box, assess


class States(TestCase):
    def drive(self, seq):
        edge = Edge()
        return [edge.update(Frame(s, (1, 2), n / 3), n / 3 + 0.05) for n, s in enumerate(seq.split())]

    def test_running_needed(self):
        self.assertEqual(self.drive("idle idle idle idle idle")[-1], "idle")
        self.assertNotIn("returned", self.drive("running idle idle idle idle"))
        self.assertEqual(self.drive("running running idle idle idle idle idle").count("returned"), 1)
        self.assertNotIn("returned", self.drive("running running idle idle idle"))

    def test_ambiguity_disarms(self):
        for state in ["unknown", "approval", "focus", "error", "checking"]:
            self.assertNotIn("returned", self.drive(f"running running {state} idle idle idle idle"))

    def test_priority(self):
        self.assertEqual(classify({"voice"}), "idle")
        self.assertEqual(classify({"voice", "approve"}), "approval")
        self.assertEqual(classify({"voice", "run"}), "running")
        self.assertEqual(classify({"send", "approve", "run"}), "approval")
        self.assertEqual(classify({"run", "retry"}), "error")
        self.assertEqual(classify({"send", "queue"}), "running")
        self.assertNotEqual(classify({"send", "busy"}), "idle")
        self.assertNotEqual(classify({"send"}, "conflict"), "idle")
        self.assertEqual(classify(set()), "unknown")

    def test_session_and_time(self):
        edge = Edge()
        edge.update(Frame("running", (1,), 1), 1.01)
        self.assertEqual(edge.update(Frame("idle", (2,), 1.35), 1.36), "changed")
        self.assertEqual(edge.update(Frame("idle", (1,), 4), 4.1), "stale")
        self.assertEqual(Edge().update(Frame("idle", (1,), 2), 3.1), "stale")

    def test_observer_timeouts_and_stop(self):
        a = Observer((0, 0))
        a.created -= 18
        self.assertEqual(a.read().state, "failed")
        a._publish(Reading("returned", time.monotonic() - 4))
        self.assertEqual(a.read().state, "stale")
        a.stop.set()
        a._publish(Reading("running", time.monotonic()))
        self.assertEqual(a.read().state, "stale")

    def test_region_scope(self):
        window = (0, 0, 960, 540)
        self.assertTrue(visible_box((902, 0, 944, 32), window, "caption"))
        for source, box in (
            ("edit", (100, 420, 128, 448)),
            ("composer", (20, 20, 52, 52)),
            ("caption", (0, 0, 96, 20)),
            ("caption", (861, 0, 959, 20)),
            ("caption", (900, 0, 970, 40)),
        ):
            self.assertFalse(visible_box(box, window, source))

    def test_skip_duplicates_veto_and_occlusion(self):
        stop = threading.Event()
        fake = Mock()
        fake.scan.return_value = Frame("idle", (1,), 0), [("composer", "send", None, None)]
        im = Image.new("RGB", (32, 32), "black")
        ImageDraw.Draw(im).rectangle((10, 10, 21, 21), fill="white")
        self.assertTrue(stop_glyph(im))
        fake.crop.return_value = im
        model = Mock()
        model.predict.return_value = ("square", 0.95, "base")
        memo = {}
        for _ in range(4):
            self.assertNotEqual(assess(fake, model, None, False, stop, memo)[0].state, "idle")
        model.predict.assert_called_once()
        fake.crop.return_value = None
        self.assertEqual(assess(fake, model, None, False, stop, memo)[0].state, "unknown")
        fake.valid.return_value = False
        self.assertEqual(assess(fake, model, None, False, stop, memo)[0].state, "focus")


class Learning(TestCase):
    def test_collect_review_train_revert(self):
        with TemporaryDirectory() as d, closing(Store(d)) as db:
            a = Image.new("RGB", (36, 36), "white")
            b = a.copy()
            ImageDraw.Draw(a).line((6, 18, 30, 18), fill="black", width=2)
            ImageDraw.Draw(b).rectangle((9, 9, 26, 26), outline="black", width=2)
            for shape, img in (("minus", a), ("square", b)):
                idx, ok = db.capture("caption", shape, img, "other", 0.2)
                self.assertTrue(ok)
                self.assertEqual(db.capture("caption", shape, img, "other", 0.2), (idx, False))
            db.transition("running")
            db.transition("running")
            db.transition("idle", idx)
            self.assertEqual(db.db.execute("SELECT count(*) FROM edges").fetchone()[0], 2)
            self.assertEqual(db.counts(), (2, 0))
            model = Model()
            with self.assertRaises(ValueError):
                db.train(model)
            while row := db.pending():
                db.review(row[0], row[2])
            version, count = db.train(model)
            self.assertEqual(count, 2)
            self.assertFalse(db.load())
            db.activate(version)
            with closing(Store(d)) as again:
                custom = Model(again.load())
                self.assertEqual(custom.predict(a)[::2], ("minus", "local"))
                self.assertEqual(custom.predict(b)[::2], ("square", "local"))
            with self.assertRaises(ValueError):
                db.activate("not-a-version")
            self.assertTrue(db.load())
            db.activate(None)
            self.assertFalse(db.load())
            db.clear()
            self.assertEqual(db.counts(), (0, 0))
            self.assertIsNone(db.pending())

    def test_wrong_region_or_label(self):
        with TemporaryDirectory() as d, closing(Store(d)) as db:
            for role, label, size in (("input", "send", 32), ("caption", "send", 32), ("caption", "minus", 97)):
                with self.assertRaises(ValueError):
                    db.capture(role, label, Image.new("RGB", (size, size)), "other", 0.1)
            with self.assertRaises(ValueError):
                db.transition("private text")
            self.assertEqual(db.counts(), (0, 0))


class GuideTests(TestCase):
    def test_wait_is_explicit_and_not_model_generated(self):
        with patch.object(guides, "infer", side_effect=AssertionError):
            for t in ["等待 Codex 空闲", "等codex恢复空闲。", "等 Codex 回到空闲"]:
                self.assertEqual(guides.plan(t)[1], (guides.Step(guides.WAIT),))
            self.assertEqual(
                guides.plan("等待 Codex 空闲后打开计算器")[1], (guides.Step(guides.WAIT), guides.Step("计算器"))
            )
            for t in ["等待Codex空闲后自动提交代码", "等Codex成功完成后打开百度", "等待 Codex 空闲后搜索 hello"]:
                with self.assertRaises(LocalError):
                    guides.plan(t)
            with self.assertRaises(LocalError):
                guides.Step(guides.WAIT).launch()
            with self.assertRaises(LocalError):
                guides.validate([dict(action=guides.WAIT, query="")], "等待Codex空闲")
            with self.assertRaises(LocalError):
                guides.validate([dict(action=a, query="") for a in ["计算器", guides.WAIT]])

    def test_saved_guide(self):
        with (
            TemporaryDirectory() as d,
            patch.object(guides, "FILE", Path(d) / "guides.json"),
            patch.object(guides.llama, "prepare"),
        ):
            guides.save_guide("下一步", (guides.Step("记事本"),))
            seq = guides.plan("等待Codex空闲后运行指南 下一步")[1]
            self.assertEqual(len(seq), 2)
            guides.save_guide("有等待", seq)
            self.assertEqual(guides.plan("运行指南 有等待")[1], seq)
            with self.assertRaises(LocalError):
                guides.plan("等Codex空闲后执行指南 有等待")

    def test_block_stale_and_release_once(self):
        from observer.panel import Perception
        import pill_focus

        for state in ["approval", "error", "changed", "timeout", "failed", "stale", "returned", "late", "cancel"]:
            local = Mock(serial=10, record=None)
            view = Perception(local)
            local.finish.side_effect = lambda text, v=view: v.cancel()
            active = Mock(waiting=True, learn=False, target=(555, 333))
            view.active = active
            view.follow = (10, (guides.Step(guides.WAIT), guides.Step("记事本")))
            active.read.return_value = Reading(
                "returned" if state in ("late", "cancel") else state, time.monotonic() - (2 if state == "late" else 0)
            )
            if state == "cancel":
                view.cancel()
            with (
                patch.object(pill_focus.api, "GetForegroundWindow", return_value=555),
                patch.object(pill_focus, "owner", return_value=333),
            ):
                view.poll()
                view.poll()
            self.assertEqual(local.perform.call_count, int(state == "returned"), state)


if __name__ == "__main__":
    main()
