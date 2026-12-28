import unittest
import tempfile
from dataclasses import replace
from threading import Event
from pathlib import Path
from unittest.mock import Mock

from composition.engine import Runtime, Refused
from composition.planner import compile_graph, parse
from composition.recipes import Store


class RecipeTest(unittest.TestCase):
    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.root = Path(folder.name)
        self.rt = Runtime(self.root / "test.db", Mock())
        self.lib = Store(self.rt)
        self.stop = Event()

    def example(self, msg="原始内容"):
        request = parse("翻译成英文，导出 TXT。原文：" + msg)
        graph = compile_graph(request, {"steps": [3], "outputs": [9], "source": "input"})
        self.rt.io.transform.return_value = msg + "!"
        return self.rt.preview(graph, self.stop, provided=msg)

    def test_replay_uses_fresh_material(self):
        p = self.example()
        with self.assertRaises(Refused):
            self.lib.record(p, approved=True)
        self.rt.deliver(p, self.stop, approved=True, path=self.root / "one.txt")
        node = p.graph.nodes[0]
        forged = replace(node, instruction=node.instruction.replace("翻译成指定语言", "改写、转述、变换风格"))
        with self.assertRaises(Refused):
            self.lib.record(replace(p, graph=replace(p.graph, nodes=(forged, *p.graph.nodes[1:]))), approved=True)
        key = self.lib.record(p, approved=True)
        self.lib.publish(key, "速译", approved=True)
        self.assertEqual(["速译"], self.lib.search("速译"))
        self.assertEqual(0, self.lib.stats("速译")["calls"])
        p = self.example("新材料")
        path = self.root / "new.txt"
        self.lib.deliver("速译", p, self.stop, approved=True, path=path)
        self.assertEqual(path.read_text("utf8"), "新材料!")
        self.assertEqual(1, self.lib.stats("速译")["success_rate"])
        self.assertNotIn("新材料".encode(), self.rt.path.read_bytes())
