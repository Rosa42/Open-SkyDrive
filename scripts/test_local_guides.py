"""Run with the project's venv and scripts on the Python path."""
from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import Mock, patch

import local_guides as g
from local_llama import LocalError


class LocalTests(TestCase):
    def test_direct_request_and_guide_do_not_require_model(self):
        with TemporaryDirectory() as d, patch.object(g,"FILE",Path(d)/"guides.json"), \
                patch.object(g.llama,"prepare"), patch.object(g.llama,"request",side_effect=AssertionError):
            source, steps = g.plan("帮我打开浏览器， 然后打开百度")
            self.assertEqual(source, "本机快捷")
            self.assertEqual(steps[0].url(),"https://www.baidu.com/")
            steps += (g.Step("记事本"),)
            g.save_guide("开工",steps)
            self.assertEqual(g.plan("运行指南 开工。")[1],steps)
            with self.assertRaises(LocalError):
                g.save_guide("开工",steps)
            with self.assertRaises(LocalError):
                g.plan("运行指南 没有这个")
            g.FILE.write_text('{"开工":[{"action":"shell","query":"anything"}]}',encoding="utf8")
            with self.assertRaises(LocalError):
                g.plan("运行指南 开工")

    def test_right_target_and_literal_query(self):
        for action,query,task in [("谷歌","","打开百度"),("记事本","test","记事本"),
                                  ("必应搜索","另一个词","必应搜索天气"),("cmd","","cmd"),
                                  ("百度搜索","secret","搜索secret")]:
            with self.subTest(action=action,query=query), self.assertRaises(LocalError):
                g.validate([dict(action=action,query=query)],task)
        with self.assertRaises(LocalError):
            g.validate([dict(action="记事本",query="")]*7)
        self.assertEqual(g.Step("必应搜索","C++").url(),"https://www.bing.com/search?q=C%2B%2B")

    def test_unsupported_never_dispatched(self):
        with patch.object(g,"infer",side_effect=AssertionError):
            for text in ["删除文件", "不要打开百度","搜索密码","发送验证码"]:
                with self.subTest(text=text), self.assertRaises(LocalError):
                    g.plan(text)

    def test_empty_search_only_maps_to_explicit_home_page(self):
        output = [dict(action="记事本",query=""),dict(action="百度搜索",query="")]
        self.assertEqual(g.validate(output,"同时开一下记事本和百度"),
                         (g.Step("记事本"),g.Step("百度")))
        with self.assertRaises(LocalError):
            g.validate(output,"先开记事本，然后用百度搜索")

    def test_dispatch_only_fixed_paths(self):
        with patch.object(g.os,"startfile") as browser, patch.object(g.subprocess,"Popen") as popen:
            g.Step("百度").launch()
            browser.assert_called_once_with("https://www.baidu.com/")
            g.Step("计算器").launch()
            exe = Path(g.os.environ["SystemRoot"]) / "System32" / "calc.exe"
            popen.assert_called_once_with([str(exe)],cwd=exe.parent,shell=False)

    def test_local_failure_does_not_fallback(self):
        with patch.object(g.llama,"ensure_server",side_effect=LocalError("offline")), \
                patch.object(g.os,"startfile",side_effect=AssertionError), \
                self.assertRaisesRegex(LocalError,"offline"):
            g.plan("调出计算器")

    def test_search_and_open_are_two_reviewable_steps(self):
        cases = (
            ("用必应搜天空并打开计算器", "必应搜索", "天空", "计算器"),
            ("搜索 llama.cpp，然后打开记事本", "百度搜索", "llama.cpp", "记事本"),
            ("打开浏览器，搜索天气，再打开知乎", "百度搜索", "天气", "知乎"),
            ("用谷歌搜索 C++，再启动计算器", "谷歌搜索", "C++", "计算器"),
        )
        with patch.object(g, "infer", side_effect=AssertionError):
            for task, search, query, target in cases:
                with self.subTest(task=task):
                    self.assertIsNone(g.direct(task))
                    _, steps = g.plan(task)
                    self.assertEqual(steps, (g.Step(search, query), g.Step(target)))

    def test_search_cannot_swallow_another_action(self):
        with self.assertRaisesRegex(LocalError, "分步"):
            g.validate([dict(action="必应搜索", query="天空并打开计算器")], "用必应搜天空并打开计算器")
        with patch.object(g, "infer", side_effect=AssertionError):
            for task in ("搜索天气，点击第一个结果", "搜索天气再打开未知站点"):
                with self.subTest(task=task), self.assertRaisesRegex(LocalError, "分步"):
                    g.plan(task)

    def test_two_steps_require_review_even_with_browser_lease(self):
        from pill_local_ui import LocalPanel

        task = "用必应搜天空并打开计算器"
        source, steps = g.plan(task)
        panel = Mock(serial=1, record=None, events=Queue())
        panel.app.quick.get.return_value = True
        panel.events.put((1, task, True, source, steps, None))
        with patch("pill_browser.remaining", return_value=600), patch(
            "pill_local_ui.messagebox.askyesno", return_value=False
        ) as confirm:
            LocalPanel.poll(panel)
        confirm.assert_called_once()
        panel.perform.assert_not_called()


if __name__ == "__main__":
    main()
