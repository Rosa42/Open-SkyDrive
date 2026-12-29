from unittest import TestCase
from unittest.mock import patch

from composition.engine import Refused
from composition.local import Local
from composition.quality import issue


def instruction(label, goal=""):
    return f"只完成当前步骤「{label}」，不要提前执行后续步骤。完整要求为「{goal}」"


class TextChecks(TestCase):
    def test_retry_anchors_time_to_original(self):
        spec = instruction("润色", "润色成礼貌请求")
        first = "请在下周五来取书，谢谢。"
        corrected = "请在周五来取书，谢谢。"
        replies = [{"choices": [{"finish_reason": "stop", "message": {"content": t}}]} for t in (first, corrected)]
        with patch("local_llama.ensure_server"), patch("local_llama.request", side_effect=replies) as req:
            self.assertEqual(Local().transform("周五来取书。", spec), corrected)
            correction = req.call_args.args[1]["messages"][0]["content"]
            self.assertIn("「周五」", correction)
            self.assertNotIn("下周五", correction)
            self.assertNotIn("周五", issue(spec, "周五来取书。", first))

    def test_chinese_hour_can_be_translated_to_numeric_time(self):
        spec = instruction("翻译成指定语言", "翻译成英文")
        self.assertFalse(issue(spec, "八点在公园见。", "Meet at the park at 8:00."))
        self.assertFalse(issue(spec, "十八点出发。", "Leave at 18:00."))
        self.assertTrue(issue(spec, "八点在公园见。", "Meet at the park at 9:00."))
        self.assertTrue(issue(spec, "八点见。", "Meet at 8:45."))
        self.assertTrue(issue(spec, "八点接3人。", "Pick up at 8:00."))
        self.assertTrue(issue(spec, "在公园见。", "Meet at the park at 8:00."))

    def test_conjoined_processing_verbs_are_separate(self):
        from composition.quality import writing_request

        goal = "将原文提炼成摘要并翻译为英文，写入记事本"
        self.assertEqual(writing_request(instruction("总结、概括、缩写为摘要", goal)), "将原文提炼成摘要")
        self.assertEqual(writing_request(instruction("翻译成指定语言", goal)), "翻译为英文")
        topic = "写一首包含柳树和燕子的小诗"
        self.assertEqual(writing_request(instruction("原创撰写", topic)), topic)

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

    def test_creation_before_translation_fits_delivery_limit(self):
        spec = instruction("原创撰写", "写一个小故事，然后翻译成英文，放到记事本")
        result = {"choices": [{"finish_reason": "stop", "message": {"content": "小狐狸在森林里迷路了。"}}]}
        with patch("local_llama.ensure_server"), patch("local_llama.request", return_value=result) as req:
            self.assertEqual(Local().create(spec), "小狐狸在森林里迷路了。")
            system = req.call_args.args[1]["messages"][0]["content"]
            self.assertIn("40个汉字", system)
            self.assertIn("220个字符", system)
            self.assertEqual(req.call_args.args[1]["max_tokens"], 64)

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
