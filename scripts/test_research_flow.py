"""Replay the pill's research flow with fake external boundaries and real XLSX files."""

from pathlib import Path
from queue import Queue
from tempfile import TemporaryDirectory
from threading import Event
import unittest
from unittest.mock import AsyncMock, Mock, patch
from xml.etree import ElementTree
from zipfile import ZipFile

import httpx

from local_llama import LocalError
from pill_local_ui import LocalPanel
from research import baidu, cloud, excel, recognize, runner

REQUEST = recognize("帮我百度一下有哪些openskydive的开源插件，调研汇总一个EXCEL表单给我")
REPO = "example/openskydive"
ROW = {"id": 0, "line": 0, "kind": "宿主插件", "name": "Orca", "host": "Host", "summary": "插件说明"}


class ResearchFlow(unittest.TestCase):
    def setUp(self):
        self.folder = Path(self.enterContext(TemporaryDirectory()))
        self.enterContext(patch.object(excel, "REPORTS", self.folder / "reports"))
        self.launch = self.enterContext(patch.object(runner.Step, "launch"))
        self.read = self.enterContext(patch.object(baidu, "read", return_value=(True, [REPO])))
        self.provider = cloud.Cloud.__new__(cloud.Cloud)
        self.provider.ask = AsyncMock(side_effect=[{"term": "plugin"}, {"rows": [ROW]}])
        self.enterContext(patch.object(runner, "Cloud", return_value=self.provider))
        client = httpx.AsyncClient(transport=httpx.MockTransport(self.reply))
        self.enterContext(patch.object(runner.httpx, "AsyncClient", return_value=client))
        self.render = self.enterContext(patch.object(excel, "render", wraps=excel.render))
        self.requests = []
        self.stages = []
        self.stop = Event()

    def reply(self, req):
        self.requests.append(req.url.path)
        info = {"full_name": REPO, "license": {"spdx_id": "MIT"}}
        if req.url.path == "/search/repositories":
            return httpx.Response(200, json={"items": [info, {"full_name": "unrelated/repo"}]})
        if req.url.path == f"/repos/{REPO}":
            return httpx.Response(200, json=info)
        if req.url.path == f"/{REPO}/HEAD/README.md":
            return httpx.Response(200, text="See docs/plugins.md\nold plugin example")
        if req.url.path == f"/{REPO}/HEAD/docs/plugins.md":
            return httpx.Response(200, text="Orca plugin for Host")
        raise AssertionError(str(req.url))

    def collect(self, cancel_at=None):
        def progress(stage, **data):
            self.stages.append(stage)
            if stage == cancel_at:
                self.stop.set()

        return runner.run(REQUEST, self.stop, progress)

    def check_book(self, matched):
        path, actual_match, count = self.collect()
        self.assertEqual((actual_match, count), (matched, 1))
        self.assertEqual(list(excel.REPORTS.iterdir()), [path])
        with ZipFile(path) as book:
            self.assertIsNone(book.testzip())
            shared = ElementTree.fromstring(book.read("xl/sharedStrings.xml"))
            strings = ["".join(item.itertext()) for item in shared]
            sheet = ElementTree.fromstring(book.read("xl/worksheets/sheet1.xml"))
            cells = {c.get("r"): strings[int(c.findtext("{*}v"))] for c in sheet.findall(".//{*}c[@t='s']")}
            self.assertEqual(
                [cells[x] for x in ("B4", "E4", "F4", "H4")], ["Orca", REPO, "MIT", "Orca plugin for Host"]
            )
            links = ElementTree.fromstring(book.read("xl/worksheets/_rels/sheet1.xml.rels"))
            self.assertEqual(
                [link.get("Target") for link in links], [f"https://github.com/{REPO}/blob/HEAD/docs/plugins.md"]
            )
            self.assertIn("已读取百度结果页" if matched else "未确认读到结果页", "\n".join(strings))
            self.assertIsNone(sheet.find(".//{*}f"))

    def test_grounded_export(self):
        self.check_book(True)
        self.assertEqual(self.stages, ["search", "verify", "summarize", "export"])
        self.assertEqual(self.provider.ask.await_count, 2)

    def test_unavailable_screen_is_disclosed(self):
        self.read.side_effect = TimeoutError()
        self.check_book(False)
        self.assertIn("unavailable", self.stages)

    def test_invalid_citation_stops_export(self):
        self.provider.ask.side_effect = [{"term": "plugin"}, {"rows": [{**ROW, "line": 99}]}]
        with self.assertRaises(LocalError):
            self.collect()
        self.render.assert_not_called()
        self.assertFalse(excel.REPORTS.exists())

    def test_stop_at_search(self):
        with self.assertRaises(LocalError):
            self.collect("search")
        self.launch.assert_not_called()
        self.provider.ask.assert_not_awaited()

    def test_stop_at_verification(self):
        with self.assertRaises(LocalError):
            self.collect("verify")
        self.assertEqual(self.requests, ["/search/repositories"])
        self.assertEqual(self.provider.ask.await_count, 1)

    def test_stop_at_summary(self):
        with self.assertRaises(LocalError):
            self.collect("summarize")
        self.assertEqual(self.provider.ask.await_count, 1)
        self.render.assert_not_called()

    def test_stop_at_export(self):
        with self.assertRaises(LocalError):
            self.collect("export")
        self.render.assert_not_called()
        self.assertFalse(excel.REPORTS.exists())

    def test_stop_after_rename_preserves_receipt(self):
        publish = excel.publish

        def save_then_stop(*args):
            path = publish(*args)
            self.stop.set()
            return path

        with patch.object(excel, "publish", side_effect=save_then_stop):
            self.check_book(True)

    def test_cancelled_panel_can_recover_finished_file_without_finishing_a_new_task(self):
        panel = LocalPanel.__new__(LocalPanel)
        panel.perception = Mock()
        panel.serial, panel.events = 2, Queue()
        panel.app, panel.reports_btn = Mock(busy=False), Mock()
        panel.last_report = None
        panel.finish = Mock()
        path = self.folder / "report.xlsx"
        path.touch()
        panel.events.put((1, None, True, "done", {"path": path, "rows": 1, "matched": True}, None))
        panel.poll()
        self.assertEqual(panel.last_report, path)
        panel.reports_btn.pack.assert_called_once()
        panel.app.busy = True
        panel.serial = 3
        panel.events.put((2, None, True, "done", {"path": self.folder / "stale.xlsx"}, None))
        panel.poll()
        self.assertEqual(panel.last_report, path)
        panel.finish.assert_not_called()


if __name__ == "__main__":
    unittest.main()
