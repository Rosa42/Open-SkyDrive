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
from screen_control.scene import Element, Snapshot, View, fuse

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

    def test_existing_outcome_disallows_action_at_either_read(self):
        for old in (replace(DONE, label="Ｄｏｎｅ"), replace(DONE, label=" Done "),
                    replace(DONE, allowed=False), replace(DONE, role="edit")):
            for first in (True, False):
                source = Mock()
                source.read.side_effect = [shot(1, RUN, old) if first else shot(1, RUN),
                                           shot(2, RUN) if first else shot(2, RUN, old)]
                with (self.subTest(old=old, first=first),
                      patch("screen_control.loop.choose", return_value=RUN),
                      patch("screen_control.loop.dispatch") as send,
                      self.assertRaises(Refused)):
                    self.controller.run(self.steps[1:2], source, W, "test")
                send.assert_not_called()

    def exercise_readback(self, result, *, valid=False, source="uia"):
        pre = shot(2, RUN)
        stamp = pre.frame.seq, pre.frame.taken
        pre = replace(pre, uia_capture=stamp, ocr_capture=stamp)
        count = 0

        def read(stop, **kw):
            nonlocal count
            count += 1
            if count == 1:
                return shot(1, RUN)
            if count == 2:
                return pre
            if count > 3:
                raise Refused("no more evidence")
            item = replace(DONE, source=source, key=() if source == "ocr" else DONE.key)
            snap = shot(3, item)
            fresh = snap.frame.seq, snap.frame.taken
            return result(replace(snap, ocr_capture=fresh, uia_capture=fresh), stamp, kw["after"])

        def dispatch(path, req, *args):
            self.journal.claim(req, "P0")
            self.journal.finish(req.action_id, "sent", 0.01)
            return Result("sent", "P0", "")

        view = Mock(read=read)
        with patch("screen_control.loop.choose", return_value=RUN), patch(
            "screen_control.loop.dispatch", side_effect=dispatch
        ) as send:
            if valid:
                self.assertEqual(len(self.controller.run(self.steps[1:2], view, W, "test")), 1)
                self.assertIsNone(self.journal.pending(W))
            else:
                with self.assertRaises(Refused):
                    self.controller.run(self.steps[1:2], view, W, "test")
                self.assertIsNotNone(self.journal.pending(W))
                with self.assertRaises(Refused):
                    self.controller.run(self.steps[1:2], view, W, "test")
        send.assert_called_once()

    def test_new_uia_confirmation(self):
        self.exercise_readback(lambda s, *_: s, valid=True)

    def test_new_ocr_confirmation(self):
        self.exercise_readback(lambda s, *_: s, valid=True, source="ocr")

    def test_readback_rejects_repeated_outcome(self):
        self.exercise_readback(lambda s, *_: replace(s, items=(DONE, replace(DONE, key=(8, 9)))))

    def test_readback_rejects_edit_with_matching_text(self):
        self.exercise_readback(lambda s, *_: replace(s, items=(replace(DONE, role="edit"),)))

    def test_readback_rejects_window_resize(self):
        self.exercise_readback(lambda s, *_: replace(s, frame=replace(s.frame, rect=(0, 0, 100, 110))))

    def test_readback_rejects_pre_action_ocr_in_later_frame(self):
        self.exercise_readback(lambda s, old, _: replace(s, ocr_capture=old), source="ocr")

    def test_readback_rejects_ambiguous_uia_time(self):
        self.exercise_readback(lambda s, _, t: replace(s, uia_capture=(s.frame.seq, t)))

    def test_readback_rejects_future_source(self):
        self.exercise_readback(lambda s, *_: replace(s, uia_capture=(s.frame.seq + 1, s.frame.taken + 1)))

    def test_readback_rejects_unknown_uia_identity(self):
        self.exercise_readback(lambda s, *_: replace(s, items=(replace(DONE, key=()),)))

    def test_readback_rejects_missing_ocr_stamp(self):
        self.exercise_readback(lambda s, *_: replace(s, ocr_capture=None), source="ocr")

    def test_view_refreshes_static_ocr_once_per_lower_bound(self):
        view = View(W, "test")
        key = (self.s.frame.rect, b"same")
        first = self.s.frame
        view.latest = (key, first)
        view.ocr = Mock(read=Mock(return_value=[]))
        worker = threading.Thread(target=view._words, daemon=True)
        worker.start()
        try:
            with view.changed:
                self.assertTrue(view.changed.wait_for(lambda: view.words is not None, 1))
                before = time.monotonic()
                new = shot(2, RUN).frame
                view.latest = (key, new)
                view.controls = (key, new.taken, (RUN,), new.seq)
                view.changed.notify_all()
            original = view.read(self.stop, need_ocr=True)
            self.assertEqual(original.ocr_capture, (first.seq, first.taken))
            for _ in range(2):
                current = view.read(self.stop, need_ocr=True, after=before, timeout=1)
                self.assertEqual(current.ocr_capture, (new.seq, new.taken))
            self.assertEqual(view.ocr.read.call_count, 2)
            self.stop.set()
            with self.assertRaises(Refused):
                view.read(self.stop, need_ocr=True, after=new.taken)
        finally:
            view.close()
            worker.join(2)
            self.assertFalse(worker.is_alive())

    def test_optional_observations_cannot_change_model_input_or_dispatch(self):
        from adaptive.observation_memory import ObservationMemory

        for fault in ("off", "none", "gap", "cached", "error", "patch", "repeat"):
            with self.subTest(fault=fault):
                memory = None if fault == "off" else ObservationMemory("task")
                controller = Controller(self.journal, self.stop, facts=memory)
                first = shot(1, INPUT)
                old = first.frame.seq, first.frame.taken
                first = replace(first, uia_capture=old)
                current = shot(3 if fault == "gap" else 2, INPUT)
                stamp = current.frame.seq, current.frame.taken
                current = replace(current, uia_capture=old if fault == "cached" else stamp)
                if fault == "patch":
                    current.frame.image.putpixel(INPUT.center, (1, 1, 1))
                if fault == "repeat":
                    current = first
                if fault == "error":
                    memory.record = Mock(side_effect=RuntimeError("not for export"))
                source = Mock()
                source.read.side_effect = [first, current]

                def dispatch(*args, memory=memory):
                    if memory is not None:
                        self.assertFalse(memory._memory._facts)
                    return Result("verified", "P0", "")

                with (patch("screen_control.loop.choose", return_value=INPUT) as select,
                      patch("screen_control.loop.dispatch", side_effect=dispatch) as send):
                    receipts = controller.run(self.steps[:1], source, W, "test")
                self.assertEqual(select.call_args.args, (self.steps[0], (INPUT,)))
                self.assertEqual(len(receipts), 1)
                self.assertEqual(send.call_count, 1)
                self.assertEqual(source.read.call_count, 2)
                if memory is not None:
                    stats = memory.stats
                    self.assertEqual(stats.get("continued", 0), int(fault == "none"))
                    if fault == "cached":
                        self.assertEqual(stats["uia_unaligned"], 1)
                    if fault == "error":
                        self.assertGreater(stats["error"], 0)
                    for word in (INPUT.label, "demo", "not for export", str(INPUT.box)):
                        self.assertNotIn(word, str(stats))

    def test_direct_evidence_before_local_selection(self):
        from adaptive.observation_memory import ObservationMemory

        for fault in ("fresh", "cached", "recovered", "changed", "key", "duplicate", "effect", "missing",
                      "future", "mixed", "epoch", "stop", "failure", "order", "closed", "unknown"):
            with self.subTest(fault=fault):
                stop = threading.Event()
                memory = ObservationMemory("task")
                controller = Controller(self.journal, stop, facts=memory, require_direct=True)
                if fault == "failure":
                    memory.record = Mock(side_effect=RuntimeError("private"))
                if fault == "closed":
                    memory.discard(close=True)
                source = Mock()

                def read(token, source=source, fault=fault, **kw):
                    n = source.read.call_count
                    snap = shot(n + 1, RUN)
                    stamp = snap.frame.seq, snap.frame.taken
                    old = (1, stamp[1] - 0.1)
                    if n == 1:
                        stamp = {"fresh": stamp, "missing": None, "mixed": (1, stamp[1]),
                                 "failure": stamp, "closed": stamp, "future": (3, stamp[1] + 1)}.get(fault, old)
                    elif n == 2 and fault != "fresh":
                        self.assertIn("after", kw)
                        if fault == "stop":
                            token.set()
                        if fault == "order":
                            snap = replace(snap, frame=replace(snap.frame, seq=2))
                        if fault == "epoch":
                            snap = replace(snap, frame=replace(snap.frame, epoch="other"))
                        if fault == "changed":
                            snap.frame.image.putpixel(RUN.center, (1, 2, 3))
                        if fault == "key":
                            snap = replace(snap, items=(replace(RUN, key=(9,)),))
                        if fault == "cached":
                            stamp = old
                        if fault in ("duplicate", "effect"):
                            snap = replace(snap, items=(RUN, RUN if fault == "duplicate" else DONE))
                    if n == (3 if fault == "fresh" else 4):
                        snap = replace(snap, items=(DONE,))
                    return replace(snap, uia_capture=stamp)

                source.read.side_effect = read
                status = "unknown" if fault == "unknown" else "verified"
                with (patch("screen_control.loop.choose", return_value=RUN) as select,
                      patch("screen_control.loop.dispatch", return_value=Result(status, "P0", "")) as send):
                    if fault in ("fresh", "recovered"):
                        self.assertEqual(len(controller.run(self.steps[1:2], source, W, "test")), 1)
                    else:
                        with self.assertRaises(Refused):
                            controller.run(self.steps[1:2], source, W, "test")
                allowed = fault in ("fresh", "recovered", "unknown")
                self.assertEqual(select.call_count, int(allowed))
                self.assertEqual(send.call_count, int(allowed))
                self.assertFalse(memory._memory._facts)
                reads = {"fresh": 3, "recovered": 4, "missing": 1, "future": 1, "mixed": 1, "failure": 1,
                         "closed": 1, "unknown": 3}
                self.assertEqual(source.read.call_count, reads.get(fault, 2))

    def test_direct_evidence_pill_recorder_failure_is_not_a_fallback(self):
        from pill_screen import control_facts

        with patch("adaptive.observation_memory.ObservationMemory", side_effect=ImportError):
            facts = control_facts(require_direct=True)
        source = Mock()
        with patch("screen_control.loop.choose") as select, self.assertRaises(Refused):
            ctrl = Controller(self.journal, self.stop, facts=facts, require_direct=True)
            ctrl.run(self.steps[:1], source, W, "test")
        source.read.assert_not_called()
        select.assert_not_called()

    def test_refusal_discards_first_observation(self):
        from adaptive.observation_memory import ObservationMemory

        memory = ObservationMemory("task")
        controller = Controller(self.journal, self.stop, facts=memory)
        first = shot(1, INPUT)
        source = Mock()
        source.read.return_value = replace(first, uia_capture=(first.frame.seq, first.frame.taken))

        def refuse(*args, **kwargs):
            self.assertEqual(memory.stats.get("direct"), 1)
            raise Refused("no choice")

        with (patch("screen_control.loop.choose", side_effect=refuse),
              patch("screen_control.loop.dispatch") as send, self.assertRaises(Refused)):
            controller.run(self.steps[:1], source, W, "test")
        send.assert_not_called()
        self.assertFalse(memory._memory._facts)

    def test_pill_task_counters_require_explicit_opt_in(self):
        import os
        from pill_screen import control_facts

        with patch.dict(os.environ, FREEFALL_CONTROL_FACTS="0"), patch(
            "adaptive.observation_memory.ObservationMemory"
        ) as init:
            self.assertIsNone(control_facts())
            init.assert_not_called()
        with patch.dict(os.environ, FREEFALL_CONTROL_FACTS="1"):
            one, two = control_facts(), control_facts()
            self.assertIsNot(one, two)
            self.assertEqual(one.stats, {})
            self.assertNotEqual(one._task, two._task)
            one.discard(close=True)
            two.discard(close=True)
            with patch("adaptive.observation_memory.ObservationMemory", side_effect=ImportError):
                self.assertIsNone(control_facts())
