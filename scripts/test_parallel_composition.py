from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

from composition.engine import Runtime, Refused
from composition.planner import parse
from composition.parallel import Fence, plan


class Overlap(TestCase):
    def setUp(self):
        d = TemporaryDirectory()
        self.addCleanup(d.cleanup)
        self.io = Mock()
        self.io.create.return_value = "雨后天晴"
        self.io.transform.return_value = "Clear after rain"
        self.rt = Runtime(Path(d.name) / "test.db", self.io)
        self.fence = Fence()
        self.stamp = self.fence.issue()
        self.task = parse("写一句关于雨的短文，然后译成英文，写入记事本")
        self.answer = dict(source="original", steps=[1, 3], outputs=[8])

    def call(self, cloud, **kw):
        return plan(
            self.rt,
            self.task,
            Event(),
            fence=self.fence,
            stamp=self.stamp,
            approved=True,
            cloud=cloud,
            local=lambda _: self.answer,
            **kw,
        )

    def test_prefix_reused_and_approval_expires(self):
        result = self.call(lambda _: self.answer)
        self.assertEqual(result.provider, "cloud")
        self.io.create.assert_called_once()
        self.io.transform.assert_called_once()
        self.assertEqual(self.io.transform.call_args.args[0], "雨后天晴")
        self.assertEqual(result.preview.text, "Clear after rain")
        self.fence.issue()
        with self.assertRaises(Refused):
            self.rt.deliver(result.preview, Event(), approved=True)
        self.io.open_editor.assert_not_called()

    def test_unknown_output_rejected_without_replaying_prefix(self):
        result = self.call(lambda _: {**self.answer, "outputs": [8, 9]})
        self.assertEqual(result.provider, "local")
        self.io.create.assert_called_once()
        self.io.open_editor.assert_not_called()
        with self.assertRaises(Refused):
            self.call(lambda _: self.answer)

    def test_required_cloud(self):
        with self.assertRaises(Refused):
            self.call(lambda _: None, require_cloud=True)
        self.assertIsNone(self.rt.current)
