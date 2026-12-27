from contextlib import closing
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from screen_control.core import Journal, Refused, Window
from screen_control.loop import Step, Receipt
from screen_control.skills import Library
from screen_control.traces import Trails


class Learning(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        root = Path(temp.name)
        self.lib = Library(root / "lib.db")
        self.log = Journal(root / "log.db")
        self.db = Trails(root / "trails.db")
        self.w = Window(7, 8, 9, "test")
        self.steps = (Step("set", "Input", "sensitive-value"), Step("invoke", "Run", expect="Ready"))
        with closing(self.log.connect()) as db:
            for i in range(4):
                db.execute(
                    "INSERT INTO action VALUES(?,7,8,9,?,'P0','verified',1,9)", (str(i), "invoke" if i % 2 else "set")
                )
        self.receipts = [Receipt(str(i), "P0", "uia", 1, 9) for i in range(4)]
        scope = patch("screen_control.traces.scope_for", return_value="app")
        scope.start()
        self.addCleanup(scope.stop)

    def test_projection_and_coalescing(self):
        s = self.steps
        self.db.record(self.log, self.w, s, self.receipts[:2])
        self.db.record(self.log, self.w, s, self.receipts[:2])
        self.db.record(self.log, self.w, (Step("set", "Input", "second-value"), s[1]), self.receipts[2:])
        self.assertFalse(self.db.drafts("app"))
        with patch("screen_control.traces.summarize", return_value="执行样例") as model:
            self.db.learn()
            self.db.learn()
        self.assertEqual(model.call_count, 1)
        for value in ("sensitive-value", "second-value"):
            self.assertNotIn(value, str(model.call_args))
            self.assertNotIn(value.encode(), self.db.path.read_bytes())
        self.assertFalse(self.db.drafts("other"))
        (draft,) = self.db.drafts("app")
        self.assertEqual(draft.count, 2)
        self.assertFalse(self.lib.active("app"))
        with self.assertRaises(Refused):
            self.db.publish(self.lib, draft, "执行样例", approved=False)
        skill = self.db.publish(self.lib, draft, "执行样例", approved=True)
        self.assertEqual(skill.bind(["new"])[0].text, "new")
        self.assertFalse(self.db.drafts("app"))

    def test_unverified_or_wrong_window_never_learned(self):
        for receipts in (self.receipts[:1], self.receipts[:1] * 2, self.receipts[1:3]):
            with self.assertRaises(Refused):
                self.db.record(self.log, self.w, self.steps, receipts)
        with closing(self.log.connect()) as db:
            db.execute("UPDATE action SET status='sent' WHERE id='1'")
        with self.assertRaises(Refused):
            self.db.record(self.log, self.w, self.steps, self.receipts[:2])
        with self.assertRaises(Refused):
            self.db.record(self.log, Window(10, 8, 9, "test"), self.steps, self.receipts[2:])

    def test_dangerous_or_dynamic_fields(self):
        for label in ("name@org.com", "https://server", "验证码", "13500001234", "sensitive-value"):
            with self.assertRaises(Refused):
                self.db.record(
                    self.log, self.w, (self.steps[0], Step("invoke", "Run", expect=label)), self.receipts[:2]
                )

    def test_model_error_keeps_review_and_discard(self):
        self.db.record(self.log, self.w, self.steps, self.receipts[:2])
        with patch("screen_control.traces.summarize", side_effect=TimeoutError):
            self.db.learn()
        (draft,) = self.db.drafts("app")
        self.lib.publish("app", "已有", self.steps)
        with self.assertRaises(Refused):
            self.db.publish(self.lib, draft, "已有", approved=True)
        self.db.discard(draft)
        self.assertFalse(self.db.drafts("app"))
        with self.assertRaises(Refused):
            self.db.publish(self.lib, draft, "新建", approved=True)
