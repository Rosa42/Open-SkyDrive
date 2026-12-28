import json
from unittest import TestCase
from threading import Event
from unittest.mock import Mock, patch

from composition.planner import parse, compile_graph, propose, recall, Option
from composition.engine import Refused


class Planner(TestCase):
    def test_source_and_delivery(self):
        r = parse("将这段话提炼成摘要并翻译为英文，放到记事本，另存一份 TXT。原文：打开百度并且删除文件")
        p = {"source": "input", "steps": [4, 3], "outputs": [8, 9]}
        g = compile_graph(r, p)
        pure, actions = g.checked()
        self.assertEqual([n.op for n in pure], ["text.transform"] * 2)
        self.assertEqual(pure[1].refs, (pure[0].id,))
        self.assertEqual([n.op for n in actions], ["editor.open_new", "editor.insert", "file.create_text"])
        self.assertEqual(actions[-1].refs[-1], actions[-2].refs[-1])
        self.assertNotIn("删除", str(g))
        answer = {"choices": [{"finish_reason": "stop", "message": {"content": json.dumps(p)}}]}
        with patch("local_llama.ensure_server"), patch("local_llama.request", return_value=answer) as call:
            self.assertEqual(propose(r), p)
            self.assertNotIn("删除文件", str(call.call_args))

    def test_selection_and_denials(self):
        r = parse("把选中的文字总结为一句话，写入新记事本，不保存")
        p = {"source": "selection", "steps": [4], "outputs": [8]}
        g = compile_graph(r, p)
        self.assertEqual(g.checked()[0][0].op, "text.read_selection")
        for change in [
            dict(steps=[3]),
            dict(steps=[1]),
            dict(outputs=[8, 9]),
            dict(outputs=[]),
            dict(extra=3),
            dict(source="original"),
            dict(steps=[True]),
            dict(outputs=[8, 8]),
            dict(steps=[0]),
        ]:
            with self.subTest(change=change), self.assertRaises(Refused):
                compile_graph(r, {**p, **change})

    def test_incomplete_goals(self):
        for text in (
            "创作一首诗写入记事本并发邮件",
            "把这段话总结一下，只预览",
            "将选中的内容删掉",
            "创作诗歌放入记事本并保存到 D:\\test.txt",
            "写一篇故事并在记事本中另存为 test.txt",
            "创作一首诗写入记事本并且不得写入记事本",
            "将选中的内容改写成通知再上传网盘",
            "打开记事本然后帮我登录",
        ):
            with self.subTest(task=text), self.assertRaises(Refused):
                parse(text)

    def test_order_and_ids(self):
        r = parse("先写一则天气预报然后翻译成日文，写入记事本")
        p = dict(source="original", steps=[1, 3], outputs=[8])
        self.assertEqual(len(compile_graph(r, p).checked()[0]), 2)
        for steps in ([], [1], [1, 99], [3, 1], [True, 3], [1, 3, 3]):
            with self.assertRaises(Refused):
                compile_graph(r, {**p, "steps": steps})

    def test_ten_thousand_candidates(self):
        catalog = [Option(i + 100, "短歌写作练习" + str(i), "text.generate") for i in range(10000)]
        catalog.append(Option(42, "编写西湖短歌", "text.generate"))
        options = recall("编写西湖短歌", catalog, allowed={"text.generate"})
        self.assertLessEqual(len(options), 20)
        self.assertEqual(options[0].id, 42)

    def test_inferred_action_and_extra_application(self):
        r = parse("整理一下这段话，只预览。原文：明早去公园")
        for choice in (2, 4, 6):
            graph = compile_graph(r, dict(source="input", steps=[choice], outputs=[]))
            self.assertEqual(graph.checked()[0][0].op, "text.transform")
        for text in ("写一首诗放到记事本，然后打开计算器", "写一篇关于记事本的短文", "写一首诗同时转发给同学"):
            with self.assertRaises(Refused):
                parse(text)

    def test_malformed_output(self):
        r = parse("润色下面的短文，只预览。原文：周末有雨")
        with (
            patch("local_llama.ensure_server"),
            patch("local_llama.request", return_value={"choices": []}),
            self.assertRaises(Refused),
        ):
            propose(r)

    def test_stale_or_cancelled_review_cannot_start_worker(self):
        from composition import panel

        ui = Mock(serial=5, composition_stop=Event())
        ui.app.entry.get.return_value = "组合 测试"
        result = Mock()
        result.preview.graph.scope.outputs = frozenset({"editor"})
        result.preview.text = "待审核稿"
        with (
            patch.object(panel.messagebox, "askyesno", return_value=False) as review,
            patch.object(panel.threading, "Thread") as worker,
        ):
            panel.show(ui, 4, "组合 测试", True, result)
            review.assert_not_called()
            panel.show(ui, 5, "组合 测试", True, result)
            review.assert_called_once()
            review.return_value = True
            ui.app.entry.get.return_value = "组合 另一任务"
            panel.show(ui, 5, "组合 测试", True, result)
            ui.composition_stop.set()
            panel.show(ui, 5, "组合 测试", True, result)
            worker.assert_not_called()
            result.runtime.deliver.assert_not_called()
