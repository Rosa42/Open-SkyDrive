from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch
from screen_control.skills import Library
from screen_control.loop import parse
from screen_control.core import Refused


class SkillTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Library(Path(tmp.name) / "skills.db")
        self.steps = parse("填写 Input 为 original-private-value，然后点击 Run 等待出现 Ready")
        self.skill = self.db.publish("fixture", "运行检查", self.steps, ("检查样例",))

    def test_s1_slots_and_scope(self):
        self.assertNotIn(b"original-private-value", self.db.path.read_bytes())
        self.assertEqual(self.skill.bind(["demo"])[0].text, "demo")
        for args in [[], [""], ["bad\ntext"], ["1", "2"]]:
            with self.assertRaises(Refused):
                self.skill.bind(args)
        with self.assertRaises(Refused):
            self.db.publish("fixture", "other", parse("点击 Run"))
        with self.assertRaises(Refused):
            self.db.resolve("wrong", "检查样例")

    def test_s2_pinned_and_unique(self):
        pinned = self.db.resolve("fixture", "检查样例")
        self.assertEqual(pinned, self.skill)
        same = self.db.publish("fixture", "运行检查", self.steps, ("检查样例",))
        self.assertEqual(same.version, 1)
        new = self.db.publish("fixture", "运行检查", parse("点击 Next 等待出现 Done"))
        self.assertEqual(new.version, 2)
        self.assertEqual(pinned.bind(["new"])[1].label, "Run")
        with self.assertRaises(Refused):
            self.db.resolve("fixture", "检查样例")
        with self.assertRaises(Refused):
            self.db.publish("fixture", "另一个", self.steps, ("运行检查",))

    def test_s2_no_model_for_no_candidates(self):
        with patch("guide_index.select", side_effect=AssertionError):
            with self.assertRaises(Refused):
                self.db.resolve("fixture", "天气查询", fuzzy=True)

    def test_s3_stats(self):
        self.db.begin(self.skill, "one")
        with self.assertRaises(Refused):
            self.db.begin(self.skill, "one")
        self.assertTrue(self.db.finish("one", "verified"))
        self.assertFalse(self.db.finish("one", "failed"))
        self.db.begin(self.skill, "two")
        self.db.finish("two", "failed")
        n, rate, created, last = self.db.stats(self.skill)
        self.assertEqual((n, rate), (2, 0.5))
        self.assertGreaterEqual(last, created)
