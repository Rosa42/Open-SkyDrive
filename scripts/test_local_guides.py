"""Run with the project's venv and scripts on the Python path."""
from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase, main
from unittest.mock import patch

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


if __name__ == "__main__":
    main()
