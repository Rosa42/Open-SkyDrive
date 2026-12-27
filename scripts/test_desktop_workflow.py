import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch
from screen_control.core import Journal, Request, Refused, Window
from screen_control.skills import Library
from screen_control.loop import parse
from screen_control.workflow import Flows, compile_plan, exclusive

W = Window(1, 2, 3, "fixture")


class PlanningTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        path = Path(tmp.name)
        self.lib = Library(path / "library.db")
        self.db = Journal(path / "actions.db")
        self.flows = Flows(self.lib, self.db)
        self.lib.publish("a", "初检", parse("填写 Input 为 private-arg，然后点击 Run 等待出现 Ready"))
        self.lib.publish("a", "后续", parse("点击 Launch 等待出现 Finished"))
        self.plan = compile_plan(self.lib, "a", "流程 初检 → 等待 Ready → 后续")
        self.key = self.flows.create(W, self.plan)

    def test_w1_plan(self):
        with self.assertRaises(Refused):
            compile_plan(self.lib, "a", "流程 初检 → 不存在")
        for ids in [[0], [True], [3], [], [1, 1], ["cmd"]]:
            with patch("screen_control.workflow.propose", return_value=ids), self.assertRaises(Refused):
                compile_plan(self.lib, "a", "规划 初检 然后 后续")

    def test_w2_single_writer(self):
        with exclusive(self.lib.path, self.key):
            with self.assertRaises(Refused), exclusive(self.lib.path, self.key):
                self.fail()
        with exclusive(self.lib.path, self.key):
            pass
        self.assertNotIn(b"private-arg", self.lib.path.read_bytes())

    def test_w3_recovery(self):
        first = Request(W, "set", label="Input", text="private-arg", action_id=self.key + ".0")
        self.db.claim(first, "P0")
        self.db.finish(first.action_id, "verified", 0)
        self.lib.publish("a", "初检", parse("点击 Changed 等待出现 Ready"))
        reopened = Flows(Library(self.lib.path), Journal(self.db.path))
        restored = reopened.resume(W, self.key)
        self.assertEqual(restored.cursor, 1)
        self.assertEqual(restored.steps[1].label, "Run")
        self.assertEqual(restored.slots, ())
        self.db.claim(Request(W, "invoke", label="Run", action_id=self.key + ".1"), "P0")
        with self.assertRaises(Refused):
            reopened.resume(W, self.key)
        self.db.reviewed(W, self.key + ".1")
        with self.assertRaises(Refused):
            reopened.resume(W, self.key)

    def test_w4_cancel_or_foreign(self):
        with self.assertRaises(Refused):
            self.flows.resume(Window(1, 2, 4, "fixture"), self.key)
        self.assertEqual(len(self.flows.open(W)), 1)
        self.flows.cancel(W, self.key)
        self.assertEqual(len(self.flows.open(W)), 0)
        with self.assertRaises(Refused):
            self.flows.resume(W, self.key)
