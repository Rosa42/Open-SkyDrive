"""Offline regressions for the opt-in Windows hybrid workflow."""

import asyncio
import io
from pathlib import Path
import tempfile
import threading
import unittest
from unittest.mock import AsyncMock, Mock, patch
from zipfile import ZipFile

import httpx
import pill_browser
import pill_local_ui as ui
from local_llama import LocalError
from research import baidu, cloud, excel, recognize, runner, sources

TASK = "帮我百度一下有哪些openskydive的开源插件，调研汇总一个EXCEL表单给我"
REQ = recognize(TASK)
DOC = sources.Source("example/openskydive", "MIT", "README.md", ("Orca plugin",), ("example/openskydive-orca",))
ROW = {"id": 0, "line": 0, "kind": "宿主插件", "name": "A", "host": "Orca", "summary": "调研结果"}


class ResearchTests(unittest.TestCase):
    def test_routing_without_key(self):
        self.assertEqual(REQ.query, "openskydive 开源插件")
        self.assertEqual(recognize("百度搜索 VSCode 开源插件，汇总成 Excel").project, "VSCode")
        self.assertIsNone(recognize("用百度搜索 Excel 快捷键"))
        self.assertIsNone(recognize("请启动计算器"))
        self.assertIsNone(pill_browser.destination("百度搜索 vscode 开源插件，汇总成 Excel"))
        for task in (
            "不要" + TASK,
            TASK + "并删除源文件",
            TASK.replace("openskydive", "secret"),
            "用百度搜索我的密码，汇总成Excel",
            TASK.replace("openskydive", "path/../../a"),
        ):
            with self.subTest(task=task), self.assertRaises(LocalError):
                recognize(task)

    def test_local_and_preview_and_decline_never_launch(self):
        panel = Mock(selected=ui.LOCAL, record=None)
        panel.app.busy = False
        ui.LocalPanel.run(panel, TASK, True)
        panel.start_research.assert_not_called()
        with (
            patch.object(ui.messagebox, "showinfo") as info,
            patch.object(ui.messagebox, "askyesno", return_value=False),
            patch.object(ui.threading, "Thread") as worker,
        ):
            ui.LocalPanel.start_research(panel, REQ, False)
            ui.LocalPanel.start_research(panel, REQ, True)
            info.assert_called_once()
            worker.assert_not_called()

    def test_only_exact_search_document(self):
        url = runner.Step("百度搜索", REQ.query).url()
        self.assertTrue(baidu.matches(url, REQ.query))
        self.assertFalse(baidu.matches(url, "other"))
        self.assertFalse(baidu.matches(url.replace(".com/", ".com.other/"), REQ.query))
        self.assertFalse(baidu.matches(url + "&wd=other", REQ.query))
        self.assertEqual(
            baidu.mentions("github.com/A/open-skydive and github.com/else/unrelated", REQ.project), {"A/open-skydive"}
        )

    def test_only_supported_search_term(self):
        planner = cloud.Cloud.__new__(cloud.Cloud)
        for block in ({"term": "plugin", "exec": "open"}, {"term": "http://invalid"}):
            planner.ask = AsyncMock(return_value=block)
            with self.assertRaises(LocalError):
                asyncio.run(planner.plan(REQ))

    def test_grounding_and_merge(self):
        child = sources.Source("example/openskydive-orca", "MIT", "README.md", ("Orca community plugin",))
        rows = [ROW, {**ROW, "id": 1, "name": "dedicated"}, ROW, {**ROW, "id": 8}, {**ROW, "line": -1}]
        result = cloud.parse_rows({"rows": rows}, [DOC, child])
        self.assertEqual([r.name for r in result], ["dedicated"])
        for unsafe in ({"id": False}, {"line": 1}, {"kind": "press"}, {"summary": "https://example.com"}):
            with self.assertRaises(LocalError):
                cloud.parse_rows({"rows": [{**ROW, **unsafe}]}, [DOC])

    def test_public_matching_sources_only(self):
        async def check():
            def answer(request):
                return httpx.Response(
                    200,
                    json={
                        "items": [
                            {"full_name": "A/OpenSkydive", "license": {"spdx_id": "MIT"}},
                            {"full_name": "A/Other", "license": {"spdx_id": "MIT"}},
                            {"full_name": "A/OpenSkydive-2", "license": {"spdx_id": "MIT"}, "private": True},
                            {"full_name": "B/OpenSkydive", "license": None},
                        ]
                    },
                )

            async with httpx.AsyncClient(transport=httpx.MockTransport(answer)) as c:
                self.assertEqual(await sources.metadata(c, REQ.project), [("A/OpenSkydive", "MIT")])
                self.assertEqual(await sources.metadata(c, REQ.project, hint="../../bad"), [])

        asyncio.run(check())

    def test_no_evidence_no_file(self):
        cloud_stub = Mock(plan=AsyncMock(return_value="plugin"))
        with (
            patch.object(runner.Step, "launch"),
            patch.object(baidu, "read", return_value=(False, [])),
            patch.object(sources, "metadata", return_value=[]),
            patch.object(sources, "evidence", return_value=[]),
            patch.object(excel, "publish") as publish,
            self.assertRaises(LocalError),
        ):
            asyncio.run(runner.collect(REQ, cloud_stub, threading.Event(), Mock()))
        publish.assert_not_called()
        cloud_stub.summarize.assert_not_called()

    def test_cancelled_before_dispatch(self):
        stop = threading.Event()
        stop.set()
        with (
            patch.object(runner, "Cloud"),
            patch.object(runner.Step, "launch") as launch,
            self.assertRaises(LocalError),
        ):
            runner.run(REQ, stop, Mock())
        launch.assert_not_called()

    def test_missing_key_never_launches(self):
        with (
            patch.dict(cloud.os.environ, {"OPENCODE_API_KEY": " "}),
            patch.object(runner.Step, "launch") as launch,
            self.assertRaises(LocalError),
        ):
            runner.run(REQ, threading.Event(), Mock())
        launch.assert_not_called()

    def test_untrusted_text_cannot_be_a_formula_and_cancel_leaves_no_file(self):
        docs = [sources.Source("example/openskydive", "MIT", "README.md", ("=plugin()",))]
        rows = cloud.parse_rows({"rows": [{**ROW, "name": "=1+1"}]}, docs)
        data = excel.render(REQ, docs, rows, runner.Step("百度搜索", REQ.query).url(), "未读到", "plugin")
        with ZipFile(io.BytesIO(data)) as archive:
            self.assertNotIn(b"<f>", archive.read("xl/worksheets/sheet1.xml"))
            self.assertIn(b"=1+1", archive.read("xl/sharedStrings.xml"))
        with tempfile.TemporaryDirectory() as folder, patch.object(excel, "REPORTS", Path(folder) / "results"):
            stop = threading.Event()
            stop.set()
            with self.assertRaises(LocalError):
                excel.publish(data, stop)
            self.assertEqual(list(excel.REPORTS.iterdir()), [])


if __name__ == "__main__":
    unittest.main()
