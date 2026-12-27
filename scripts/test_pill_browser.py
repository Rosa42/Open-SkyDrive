"""Regression tests for the Windows pill worker. No external actions."""
import io
import sys
from unittest import TestCase, main
from unittest.mock import patch

import pill_browser
import pill_task


class BrowserDispatchTests(TestCase):
    def test_open_after_browser_launch(self):
        for task in (
            "帮我打开浏览器， 然后打开百度",
            "打开浏览器然后打开百度",
            "请帮我打开默认浏览器，然后，进入百度首页。",
            "启动浏览器， 并访问百度官网",
            "打开百度",
        ):
            with self.subTest(task=task):
                self.assertEqual(pill_browser.destination(task), "https://www.baidu.com/")

    def test_search_and_explicit_targets(self):
        self.assertEqual(pill_browser.destination("打开浏览器搜索百度"),
                         "https://www.baidu.com/s?wd=%E7%99%BE%E5%BA%A6")
        self.assertEqual(pill_browser.destination("打开浏览器， 然后用必应搜索 C++"),
                         "https://www.bing.com/search?q=C%2B%2B")
        self.assertEqual(pill_browser.destination("打开浏览器，再打开 GitHub"), "https://github.com/")
        for request in ("打开浏览器，然后打开百度并登录", "打开浏览器，然后", "打开浏览器，然后打开未知站点",
                        "打开浏览器，搜索我的密码", "删除文件", "打开浏览器，打开file:///tmp"):
            self.assertIsNone(pill_browser.destination(request))

    def worker(self, task, mode, lease=100):
        fake = {"app": "chatgpt.exe", "hwnd": 264288, "pid": 6564}
        with (patch.object(sys, "stdin", io.StringIO(task)),
              patch.object(sys, "argv", ["pill_task.py", mode]),
              patch.object(pill_task.trace, "focus", return_value=fake),
              patch.object(pill_task.trace, "describe", return_value=fake),
              patch.object(pill_browser, "remaining", return_value=lease),
              patch.object(pill_task, "main", side_effect=AssertionError("unexpected model invocation")),
              patch.object(pill_browser.os, "startfile") as launch,
              self.assertRaises(SystemExit) as outcome):
            pill_task.run()
        return outcome.exception.code, launch

    def test_legacy_worker_and_quick(self):
        for mode in ["live", "quick", "preview"]:
            code, launch = self.worker("帮我打开浏览器， 然后打开百度", mode)
            self.assertEqual(code, 0)
            if mode == "preview":
                launch.assert_not_called()
            else:
                launch.assert_called_once_with("https://www.baidu.com/")

    def test_fail_closed(self):
        code, launch = self.worker("打开浏览器，然后打开未知站点", "live")
        self.assertIn("聊天窗口", code)
        launch.assert_not_called()
        code, launch = self.worker("打开百度", "quick", lease=0)
        self.assertIn("到期", code)
        launch.assert_not_called()


if __name__ == "__main__":
    main()
