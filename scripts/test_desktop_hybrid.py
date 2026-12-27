from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import Mock

from screen_control.core import Refused
from screen_control.hybrid import prepare, overlap
from screen_control.skills import Library
from screen_control.loop import Step, Receipt


class Hybrid(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.lib = Library(Path(temp.name) / "skills.db")
        self.first = self.lib.publish("app", "首段", [Step("set", "Input", "hidden")], ["开始"])
        self.lib.publish("app", "相同", [Step("set", "Input")])
        self.next = self.lib.publish("app", "后续", [Step("invoke", "Run", expect="Ready")])
        self.last = self.lib.publish("app", "收尾", [Step("invoke", "End", expect="Done")])
        self.brief = prepare(self.lib, "app", "协同 首段 → 后续 然后 收尾")
        self.stop = Event()
        self.action = Mock(return_value=(Receipt("a.0", "P0", "uia", 0, 0),))

    def run_plan(self, cloud, **kw):
        return overlap(self.lib, self.brief, self.action, self.stop, approved=True, cloud=cloud, **kw)

    def test_parallel_and_minimal_payload(self):
        entered = Event()
        release = Event()

        def send(data):
            entered.set()
            assert release.wait(2)
            return {"order": [1, 2]}

        def prefix():
            assert entered.wait(2)
            self.lib.publish("app", "后续", [Step("set", "Other")])
            release.set()
            return self.action.return_value

        self.action.side_effect = prefix
        model = Mock(side_effect=send)
        result = self.run_plan(model)
        self.assertEqual(result.provider, "DeepSeek")
        self.assertEqual(result.tail.stages, (self.next, self.last))
        self.assertEqual(model.call_args.args, ({"goal": "后续 然后 收尾", "skills": {1: "后续", 2: "收尾"}},))
        self.action.assert_called_once()

    def test_needs_approval_and_non_sensitive_goal(self):
        model = Mock()
        with self.assertRaises(Refused):
            overlap(self.lib, self.brief, self.action, self.stop, approved=False, cloud=model)
        model.assert_not_called()
        self.action.assert_not_called()
        for goal in ("首段", "相同", "开始", "后续 a@b.com", "后续 令牌", "https://example.com 后续"):
            with self.assertRaises(Refused):
                prepare(self.lib, "app", "协同 首段 → " + goal)

    def test_untrusted_proposal_falls_back_once(self):
        for bad in (
            {"order": [1], "cmd": "go"},
            {"order": [0]},
            {"order": [True]},
            {"order": [1, 1]},
            {"order": [3]},
            {},
        ):
            self.action.reset_mock()
            result = self.run_plan(Mock(return_value=bad), local=Mock(return_value=[2]))
            self.assertEqual(result.provider, "本机 4B")
            self.assertEqual(result.tail.stages, (self.last,))
            self.action.assert_called_once()

    def test_late_result_is_inert(self):
        release = Event()
        finished = Event()

        def send(_):
            release.wait(2)
            finished.set()
            return {"order": [1]}

        result = self.run_plan(send, timeout=0.05, local=Mock(return_value=[2]))
        release.set()
        self.assertTrue(finished.wait(1))
        self.assertEqual(result.tail.stages, (self.last,))
        self.action.assert_called_once()

    def test_stopped_or_incomplete_prefix(self):
        model = Mock(return_value={"order": [1]})
        self.action.return_value = ()
        with self.assertRaises(Refused):
            self.run_plan(model)
        self.action.side_effect = lambda: self.stop.set() or (Receipt("a.0", "P0", "uia", 0, 0),)
        with self.assertRaises(Refused):
            self.run_plan(model)
        model.reset_mock()
        with self.assertRaises(Refused):
            self.run_plan(model)
        model.assert_not_called()

    def test_both_planners_failed(self):
        with self.assertRaisesRegex(Refused, "首段已核验"):
            self.run_plan(Mock(side_effect=TimeoutError), local=Mock(return_value=[]))
        self.action.assert_called_once()
