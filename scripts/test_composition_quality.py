from unittest import TestCase
from unittest.mock import patch

from composition.engine import Refused
from composition.local import Local
from composition.quality import issue


def instruction(label, goal=""):
    return f"只完成当前步骤「{label}」，不要提前执行后续步骤。完整要求为「{goal}」"


class TextChecks(TestCase):
    def test_only_current_transformation_is_sent(self):
        from composition.quality import writing_request

        task = "先提取材料中的姓名和部门,再翻译成法语,放入记事本"
        self.assertNotIn("法语", writing_request(instruction("提取信息", task)))
        self.assertNotIn("姓名", writing_request(instruction("翻译成指定语言", task)))
        self.assertIn("法语", writing_request(instruction("翻译成指定语言", task)))
        self.assertNotIn("翻译", writing_request(instruction("原创撰写", "写一句问候语然后翻译成英语")))
        notice = instruction("原创撰写", "发布周三暂停课程的通知")
        self.assertTrue(issue(notice, None, "周三课程暂停，下周三补课。"))
        self.assertTrue(issue(notice, None, "周三（X月X日）课程暂停。"))

    def test_model_receives_writing_request_without_delivery_clauses(self):
        spec = instruction("原创撰写", "拟一则关于读书会的通知,放入新记事本,并导出 TXT,先预览")
        result = {"choices": [{"finish_reason": "stop", "message": {"content": "读书会即将开始。"}}]}
        with patch("local_llama.ensure_server"), patch("local_llama.request", return_value=result) as req:
            Local().create(spec)
            prompt = req.call_args.args[1]["messages"][-1]["content"]
            self.assertIn("读书会", prompt)
            for term in ("记事本", "TXT", "预览"):
                self.assertNotIn(term, prompt)

    def test_summary_and_factual_text(self):
        spec = instruction("总结、概括、缩写为摘要", "概括一下")
        source = "早上出发，傍晚到达，大家一路欢声笑语。"
        self.assertTrue(issue(spec, source, source))
        self.assertFalse(issue(spec, source, "旅途愉快。"))
        self.assertTrue(issue(instruction("原创撰写", "写一句标语"), None, "很长的宣传文案。" * 9))
        self.assertTrue(issue(instruction("原创撰写", "起草公告通知大家会议改期"), None, "会议在11月9日开始。"))
        self.assertFalse(issue(instruction("原创撰写", "写一段童话故事"), None, "3 只小猪。"))
        self.assertTrue(issue(instruction("翻译成指定语言", "译成英文"), "第42号", "No. 45"))

    def test_revise_only_before_preview(self):
        spec = instruction("总结、概括、缩写为摘要", "概括一下")
        source = "早上出发，傍晚到达，大家一路欢声笑语。"

        def answer(text):
            return {"choices": [{"finish_reason": "stop", "message": {"content": text}}]}

        with (
            patch("local_llama.ensure_server"),
            patch("local_llama.request", side_effect=[answer(source), answer("旅途愉快。")]) as req,
        ):
            self.assertEqual(Local().transform(source, spec), "旅途愉快。")
            self.assertEqual(req.call_count, 2)
        with (
            patch("local_llama.ensure_server"),
            patch("local_llama.request", return_value=answer(source)) as req,
            self.assertRaises(Refused),
        ):
            Local().transform(source, spec)
        self.assertEqual(req.call_count, 2)
