from pathlib import Path
from dataclasses import replace
from tempfile import TemporaryDirectory
import threading
from unittest import TestCase
from unittest.mock import Mock, patch

from composition.engine import Runtime, Refused
from composition.recovery import pending, resume, Gate, cancel
from screen_control.core import Result
from test_desktop_loop import W, RUN, shot
from test_composition import dual


class Dynamic(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.path = Path(tmp.name) / "new.txt"
        self.db = Path(tmp.name) / "tasks.db"
        self.io = Mock()
        self.io.create.return_value = "独立批准的正文"
        self.io.open_editor.return_value = (W, 100)
        self.io.insert.return_value = Result("verified", "P0", "ok")
        self.io.inspect_page.return_value = "empty"
        self.stop = threading.Event()
        self.rt = Runtime(self.db, self.io)
        self.p = self.rt.preview(dual(), self.stop)

    def test_file_condition_is_explicit(self):
        self.path.write_text("existing")
        with self.assertRaises(Refused):
            self.rt.deliver(self.p, self.stop, path=self.path, approved=True)
        result = self.rt.deliver(self.p, self.stop, path=self.path, approved=True, skip_existing=True)
        self.assertEqual(result["copy"], "skipped")
        self.assertEqual(self.path.read_text(), "existing")
        self.io.insert.assert_called_once()
        self.assertFalse(pending(self.rt))

    def test_wait_conditions_and_cancel(self):
        self.io.window = W
        self.io.observe.return_value = shot(1)
        with self.assertRaises(Refused):
            self.rt.deliver(self.p, self.stop, path=self.path, approved=True, gate=Gate(W, "Run"), timeout=0.01)
        self.io.open_editor.assert_not_called()
        (ticket,) = pending(self.rt)
        with self.assertRaises(Refused):
            resume(self.rt, ticket, self.stop, approved=True, path=self.path, text=self.p.text)
        cancel(self.rt, ticket, approved=True)
        self.assertFalse(pending(self.rt))
        self.assertFalse(self.path.exists())

    def test_wait_is_fresh_and_bound(self):
        self.io.window = W

        def observe(*_):
            snap = shot(2, RUN)
            return replace(snap, frame=replace(snap.frame, epoch=self.p.run + ".1"))

        self.io.observe.side_effect = observe
        result = self.rt.deliver(self.p, self.stop, path=self.path, approved=True, gate=Gate(W, "Run"))
        self.assertEqual(result["copy"], "verified")
        self.assertEqual(self.path.read_text(encoding="utf8"), self.p.text)

    def test_wait_must_not_launder_changed_selection(self):
        from composition.engine import Graph, Scope, Node

        g = Graph(
            Scope("selection", frozenset({"file"})),
            (Node("s", "text.read_selection"), Node("b", "text.transform", ("s",), "提取")),
            "b",
        )
        g = replace(g, nodes=(*g.nodes, Node("f", "file.create_text", ("b",))))
        self.io.window = W
        self.io.select.return_value = (W, "原文")
        self.io.transform.return_value = "批准正文"
        p = self.rt.preview(g, self.stop)

        def observe(*_):
            self.io.select.return_value = (W, "新选区")
            snap = shot(1, RUN)
            return replace(snap, frame=replace(snap.frame, epoch=p.run + ".1"))

        self.io.observe.side_effect = observe
        with self.assertRaises(Refused):
            self.rt.deliver(p, self.stop, path=self.path, approved=True, gate=Gate(W, "Run"))
        self.assertFalse(self.path.exists())

    def test_partial_progress_retargets_only_remaining_file(self):
        def written(*args):
            self.stop.set()
            return Result("verified", "P0", "ok")

        self.io.insert.side_effect = written
        with self.assertRaises(Refused):
            self.rt.deliver(self.p, self.stop, approved=True, path=self.path)
        self.stop.clear()
        rt = Runtime(self.db, self.io)
        (ticket,) = pending(rt)
        self.assertEqual(ticket.states["write"], "verified")
        new = self.path.with_name("second.txt")
        with self.assertRaises(Refused):
            resume(rt, ticket, self.stop, text=self.p.text, path=new, approved=True)
        resume(rt, ticket, self.stop, text=self.p.text, path=new, approved=True, retarget=True)
        self.assertEqual(new.read_text(encoding="utf8"), self.p.text)
        self.io.insert.assert_called_once()
        self.assertFalse(self.path.exists())

    def test_uncertain_file_never_replayed(self):
        def sent(path, text):
            path.write_text(text, encoding="utf8")
            raise SystemExit()

        with patch("composition.recovery.create_file", sent), self.assertRaises(SystemExit):
            self.rt.deliver(self.p, self.stop, approved=True, path=self.path)
        (ticket,) = pending(self.rt)
        with self.assertRaises(Refused):
            resume(
                self.rt,
                ticket,
                self.stop,
                text=self.p.text,
                path=self.path.with_name("second.txt"),
                approved=True,
                retarget=True,
            )
        self.io.insert.assert_called_once()
