"""Offline contracts. No real windows or connections here."""

import json
from dataclasses import replace
from pathlib import Path
import tempfile
import threading
import time
import unittest
from unittest.mock import Mock, patch
from PIL import Image
from screen_control.core import Frame, Window, Journal, Refused, Result
from screen_control.loop import Step, parse, Controller, choose, candidates
from screen_control.scene import Element, Snapshot, fuse

W = Window(14, 52, 123, "demo")
INPUT = Element("Input", "edit", (0, 5, 80, 25), (3, 4))
RUN = Element("Run", "button", (0, 30, 84, 52), (3, 5))
LAUNCH = Element("Launch", "text", (15, 75, 70, 86), source="ocr")
DONE = Element("Done", "text", (0, 90, 30, 100), (3, 6))


def shot(seq, *items):
    frame = Frame(W, (-100, 12, 0, 122), "test", seq, time.monotonic(), Image.new("RGB", (100, 110)))
    return Snapshot(frame, tuple(items), True, True)


class LoopTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.journal = Journal(Path(tmp.name) / "journal.db")
        self.stop = threading.Event()
        self.controller = Controller(self.journal, self.stop)
        self.s = shot(1, INPUT, RUN, LAUNCH)
        self.steps = parse("填写 Input 为 demo，然后点击 Run 等待出现 Done，然后点击 Launch 等待出现 Finished")

    def test_a1_fusion(self):
        line = {"text": "Run", "box": (9, 32, 41, 47), "confidence": 0.98}
        other = dict(line, text="Launch", box=LAUNCH.box)
        self.assertEqual(fuse((RUN,), [line, other]), (RUN, LAUNCH))
        self.assertEqual(fuse((RUN,), [dict(line, text="Send")])[0].allowed, False)
        self.assertFalse(fuse((), [dict(other, confidence=0.7)])[0].allowed)

    def test_a2_parse_and_untrusted_model(self):
        self.assertEqual(
            self.steps,
            (
                Step("set", "Input", "demo"),
                Step("invoke", "Run", expect="Done"),
                Step("invoke", "Launch", expect="Finished"),
            ),
        )
        for unsafe in [
            "点击 A，然后点击 B",
            "填写 Input 为 abc\n回车",
            "执行命令 whoami",
            "点击 删除",
            "点击 A 等待出现 ",
        ]:
            with self.subTest(unsafe=unsafe), self.assertRaises(Refused):
                parse(unsafe)
        for obj in ({"id": True}, {"id": 0}, {"id": 4}, {"id": 1, "point": [1, 1]}, {"id": 2}):
            with (
                self.subTest(obj=obj),
                patch("local_llama.ensure_server"),
                patch(
                    "local_llama.request",
                    return_value={"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(obj)}}]},
                ) as model,
            ):
                with self.assertRaises(Refused):
                    choose(self.steps[0], (INPUT, RUN))
                self.assertNotIn("demo", str(model.call_args))

    def test_a2_denied_or_ambiguous(self):
        for nodes in [
            (RUN, RUN),
            (replace(RUN, allowed=False),),
            (replace(RUN, allowed=False), replace(LAUNCH, label="Run")),
        ]:
            with self.assertRaises(Refused):
                candidates(self.steps[1], shot(1, *nodes))

    def test_a2_stale_or_replaced_after_inference(self):
        for bad in [
            replace(self.s, frame=replace(self.s.frame, epoch="old")),
            replace(self.s, frame=replace(self.s.frame, taken=0)),
            shot(2, replace(INPUT, key=(4, 4))),
        ]:
            source = Mock()
            source.read.side_effect = [self.s, bad]
            with patch("screen_control.loop.choose", return_value=INPUT), patch("screen_control.loop.dispatch") as send:
                with self.assertRaises(Refused):
                    self.controller.run(self.steps[:1], source, W, "test")
                send.assert_not_called()

    def test_a4_stop_or_indeterminate_is_terminal(self):
        for status in ("unknown", "blocked", "stop"):
            self.stop.clear()
            source = Mock()
            source.read.return_value = self.s

            def select(step, items, status=status):
                if status == "stop":
                    self.stop.set()
                return INPUT

            with (
                patch("screen_control.loop.choose", side_effect=select),
                patch("screen_control.loop.dispatch", return_value=Result(status, "P0", "reason")) as send,
            ):
                with self.assertRaises(Refused):
                    self.controller.run(self.steps, source, W, "test")
                self.assertEqual(send.call_count, int(status != "stop"))

    def test_a4_verify_requires_new_evidence(self):
        source = Mock()
        source.read.return_value = shot(2, RUN, DONE)
        with patch("screen_control.loop.choose", return_value=RUN), patch("screen_control.loop.dispatch") as send:
            with self.assertRaises(Refused):
                self.controller.run(self.steps[1:2], source, W, "test")
            send.assert_not_called()

    def test_a4_verify_exact_action(self):
        from screen_control.core import Request

        req = Request(W, "invoke", label="Run")
        self.journal.claim(req, "P0")
        self.assertFalse(self.journal.confirm(W, req.action_id))
        self.journal.finish(req.action_id, "sent", 0.01)
        self.assertFalse(self.journal.confirm(replace(W, pid=2), req.action_id))
        self.assertTrue(self.journal.confirm(W, req.action_id))
        self.assertFalse(self.journal.confirm(W, req.action_id))
