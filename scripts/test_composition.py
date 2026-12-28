from dataclasses import replace
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock

from composition.engine import Graph, Node, Runtime, Scope, Refused
from screen_control.core import Result


def dual():
    return Graph(
        Scope("original", frozenset({"editor", "file"})),
        (
            Node("write", "editor.insert", ("page", "draft")),
            Node("draft", "text.generate", instruction="写一条天气提示"),
            Node("page", "editor.open_new"),
            Node("copy", "file.create_text", ("draft",)),
        ),
        "draft",
    )


class Dataflow(TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.dest = Path(temp.name) / "example.txt"
        self.db = self.dest.with_suffix(".db")
        self.io = Mock()
        self.io.create.return_value = "晴天带伞，留给下午的雨。"
        self.io.insert.return_value = Result("verified", "P0", "ok")
        self.runtime = Runtime(self.db, self.io)
        self.stop = Event()

    def test_same_draft_two_consumers(self):
        p = self.runtime.preview(dual(), self.stop)
        self.io.open_editor.assert_not_called()
        self.assertFalse(self.dest.exists())
        self.runtime.deliver(p, self.stop, approved=True, path=self.dest)
        self.assertEqual(self.dest.read_text(encoding="utf-8"), p.text)
        self.io.insert.assert_called_once_with(self.io.open_editor.return_value, p.text, self.stop)
        self.assertEqual(self.io.create.call_count, 1)
        self.assertEqual(set(self.runtime.states(p.run).values()), {"verified"})
        for s in [p.text, "写一条天气提示", str(self.dest)]:
            self.assertNotIn(s.encode(), self.db.read_bytes())
        with self.assertRaises(Refused):
            self.runtime.deliver(p, self.stop, approved=True, path=self.dest.with_name("new.txt"))

    def test_graph_rejection_before_any_inference(self):
        g = dual()
        for nodes in [
            g.nodes[:-1],
            g.nodes + g.nodes[:1],
            g.nodes + (Node("junk", "text.generate", instruction="oops"),),
            (Node("write", "editor.insert", ("draft", "page")),) + g.nodes[1:],
            (Node("write", "editor.insert", ("page", "absent")),) + g.nodes[1:],
            (Node("draft", "text.transform", ("draft",), "循环"), g.nodes[0], *g.nodes[2:]),
            (
                *g.nodes[:-1],
                Node("copy", "file.create_text", ("other",)),
                Node("other", "text.generate", instruction="换稿"),
            ),
        ]:
            with self.subTest(nodes=nodes), self.assertRaises(Refused):
                self.runtime.preview(replace(g, nodes=nodes), self.stop)
        with self.assertRaises(Refused):
            self.runtime.preview(replace(g, scope=Scope("original", frozenset({"editor"}))), self.stop)
        self.io.create.assert_not_called()

    def test_approval_replay_and_expired_references(self):
        p = self.runtime.preview(dual(), self.stop)
        for runtime, preview, approved, path in (
            (self.runtime, p, False, self.dest),
            (self.runtime, replace(p, text="替换稿"), True, self.dest),
            (Runtime(self.db, self.io), p, True, self.dest),
            (self.runtime, p, True, None),
            (self.runtime, p, True, self.dest.with_suffix(".exe")),
        ):
            with self.assertRaises(Refused):
                runtime.deliver(preview, self.stop, approved=approved, path=path)
        self.dest.write_text("original")
        with self.assertRaises(Refused):
            self.runtime.deliver(p, self.stop, approved=True, path=self.dest)
        self.io.open_editor.assert_not_called()
        self.assertEqual(self.dest.read_text(), "original")

    def test_unknown_stops_before_file(self):
        p = self.runtime.preview(dual(), self.stop)
        self.io.insert.return_value = Result("unknown", "P0", "核对")
        with self.assertRaises(Refused):
            self.runtime.deliver(p, self.stop, approved=True, path=self.dest)
        self.assertEqual(self.runtime.states(p.run)["write"], "unknown")
        self.assertFalse(self.dest.exists())
        with self.assertRaises(Refused):
            self.runtime.deliver(p, self.stop, approved=True, path=self.dest)
        self.io.insert.assert_called_once()

    def test_selection_changed_and_no_save(self):
        self.io.select.side_effect = [(12, "原文"), (12, "新内容")]
        self.io.transform.return_value = "摘要"
        g = Graph(
            Scope("selection", frozenset({"file"})),
            (
                Node("s", "text.read_selection"),
                Node("t", "text.transform", ("s",), "摘要"),
                Node("save", "file.create_text", ("t",)),
            ),
            "t",
        )
        p = self.runtime.preview(g, self.stop)
        with self.assertRaises(Refused):
            self.runtime.deliver(p, self.stop, approved=True, path=self.dest)
        self.assertFalse(self.dest.exists())

    def test_repeated_transform_and_cancel(self):
        self.io.transform.side_effect = ["一次", "二次"]
        g = Graph(
            Scope("input", frozenset()),
            (Node("a", "text.transform", ("$input",), "改写"), Node("b", "text.transform", ("a",), "摘要")),
            "b",
        )
        p = self.runtime.preview(g, self.stop, provided="数据")
        self.assertEqual(p.text, "二次")
        self.assertEqual(self.io.transform.call_args.args[0], "一次")
        with self.assertRaises(Refused):
            self.runtime.deliver(p, self.stop, approved=True, path=self.dest)
        self.stop.set()
        with self.assertRaises(Refused):
            self.runtime.preview(dual(), self.stop)
        self.io.open_editor.assert_not_called()
