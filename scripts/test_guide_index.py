import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

import guide_index
import local_guides as guides
from local_llama import LocalError


class GuideIndexTests(unittest.TestCase):
    def test_t10_ten_thousand_not_all_sent(self):
        catalog = guide_index.Index([f"日常修复工单{i}" for i in range(10_000)])
        self.assertEqual(catalog.search("日常修复工单998"), ["日常修复工单998"])
        self.assertEqual(len(catalog.search("修复工单", limit=100)), 20)
        self.assertFalse(catalog.search("导出网站"))

    def test_t10_short_list_and_no_arguments(self):
        with (
            TemporaryDirectory() as d,
            patch.object(guides, "FILE", Path(d) / "guides.json"),
            patch.object(guides.llama, "ensure_server"),
            patch.object(guides.llama, "request") as model,
        ):
            steps = [dict(action="百度搜索", query="private record")]
            guides.FILE.write_text(json.dumps({f"日常修复工单{i}": steps for i in range(120)}), encoding="utf8")
            with self.assertRaises(LocalError):
                guides.plan("匹配指南 看电影")
            model.assert_not_called()
            model.return_value = {"choices": [{"message": {"content": '{"id":1}'}, "finish_reason": "stop"}]}
            source, selected = guides.plan("匹配指南 修复工单")
            sent = model.call_args.args[1]["messages"][1]["content"]
            self.assertNotIn("private record", sent)
            self.assertEqual(len(json.loads(sent)["候选"]), 16)
            self.assertIn(guides.revision(selected), source)
            guides.FILE.write_text(json.dumps({"日常修复工单0": [dict(action="记事本", query="")]}), encoding="utf8")
            self.assertEqual(selected[0].query, "private record")
            self.assertEqual(guides.plan("匹配指南 日常修复工单0")[1][0].action, "记事本")
            self.assertEqual(model.call_count, 1)

    def test_t10_invalid_model_selection(self):
        with patch.object(guides.llama, "ensure_server"), patch.object(guides.llama, "request") as model:
            for suggestion in ({"id": 2}, {"id": True}, {"id": 0}, {"id": 1, "action": "other"}):
                model.return_value = {
                    "choices": [{"message": {"content": json.dumps(suggestion)}, "finish_reason": "stop"}]
                }
                with self.assertRaises(LocalError):
                    guide_index.select("修复", ["修复问题"])
