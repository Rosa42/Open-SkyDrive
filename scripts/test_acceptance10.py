"""Independent hybrid graph tests. Fake cloud/desktop only, no model, network, or user window."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest import TestCase
from unittest.mock import Mock, patch

from composition.engine import Runtime
from composition.parallel import Fence, plan
from composition.planner import compile_graph, parse
from composition.recovery import Gate
from screen_control.core import Refused, Result, Window
from test_desktop_loop import RUN, shot

SOURCE = "selection-data-10-局部材料"
TITLE = "internal-app-title-10"
SECRET = "PRIVATE_FILENAME_10"
OUTPUT = "private-local-transform-10"
SELECT = parse("请把选区内容概括为一句话，写入记事本并导出一份 TXT")
INLINE = parse("请将这段话翻译成英语，只预览。原文：" + SOURCE)
ORIGINAL = parse("写一段短文，放到新记事本")
ANSWER = {"source": "selection", "steps": [4], "outputs": [8, 9]}
LETTER = {"source": "original", "steps": [1], "outputs": [8]}


class Adapter:
    def __init__(self, hwnd):
        self.window = Window(hwnd, 140 + hwnd, 480 + hwnd, "agent10")
        self.select = Mock(return_value=(self.window, TITLE, (11, 21), (20, 5, 6, 7), SOURCE))
        self.transform = Mock(return_value=OUTPUT)
        self.create = Mock(return_value=OUTPUT)
        self.open_editor = Mock(return_value=(self.window, hwnd + 10))
        self.insert = Mock(return_value=Result("verified", "P0", "observed"))


class ParallelAcceptance(TestCase):
    def setUp(self):
        tmp = TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.folder = Path(tmp.name) / SECRET
        self.folder.mkdir()
        self.rt = Runtime(self.folder / "progress.db", Adapter(901))
        self.io = self.rt.io
        self.stop = Event()
        self.fence = Fence()
        self.stamp = self.fence.issue()
        self.cloud = Mock(return_value=ANSWER.copy())
        self.local = Mock(return_value=ANSWER.copy())
        for name in ("local_llama.ensure_server", "local_llama.request"):
            self.enterContext(patch(name, side_effect=AssertionError("Unexpected model request")))

    def run_plan(self, req=SELECT, **kw):
        args = dict(fence=self.fence, stamp=self.stamp, approved=True, cloud=self.cloud, local=self.local, timeout=1.5)
        args.update(kw)
        return plan(self.rt, req, self.stop, **args)

    def assert_no_write(self):
        self.io.open_editor.assert_not_called()
        self.io.insert.assert_not_called()
        self.assertFalse(list(self.folder.glob("*.txt")))

    def test_approval_and_stop_precede_both_branches(self):
        for denied in (False, None, 1):
            with self.subTest(denied=denied), self.assertRaises(Refused):
                self.run_plan(approved=denied)
        self.stop.set()
        with self.assertRaises(Refused):
            self.run_plan()
        self.cloud.assert_not_called()
        self.local.assert_not_called()
        self.io.select.assert_not_called()
        self.assert_no_write()

    def test_entire_stamp_is_validated_before_launch(self):
        forged = (
            replace(self.stamp, node="other"),
            replace(self.stamp, revision=self.stamp.revision + 4),
            replace(self.stamp, run="unrelated"),
            Fence().issue(),
        )
        for stamp in forged:
            with self.subTest(stamp=stamp), self.assertRaises(Refused):
                self.run_plan(stamp=stamp)
        self.fence.issue()
        with self.assertRaises(Refused):
            self.run_plan()
        self.cloud.assert_not_called()
        self.local.assert_not_called()
        self.io.select.assert_not_called()

    def test_real_overlap_then_one_preview_one_delivery(self):
        entered, local_read = Event(), Event()
        selection = self.io.select.return_value

        def send(data):
            entered.set()
            if not local_read.wait(1):
                raise AssertionError("cloud and selection did not overlap")
            return ANSWER.copy()

        def read():
            local_read.set()
            if not entered.wait(1):
                raise AssertionError("selection cannot start the remote request")
            return selection

        self.cloud.side_effect = send
        self.io.select.side_effect = read
        outcome = self.run_plan()
        self.assertEqual(outcome.provider, "cloud")
        self.local.assert_not_called()
        self.cloud.assert_called_once()
        self.io.select.assert_called_once()
        self.io.transform.assert_called_once()
        self.assertEqual(self.io.transform.call_args.args[0], SOURCE)
        self.assertEqual(outcome.preview.text, OUTPUT)
        self.assertEqual(outcome.preview.selection, selection)
        self.assert_no_write()
        payload = json.dumps(self.cloud.call_args.args[0], ensure_ascii=False)
        for private in (TITLE, SOURCE, SECRET, OUTPUT, self.io.window.klass):
            self.assertNotIn(private, payload)
        path = self.folder / "copy.txt"
        self.rt.deliver(outcome.preview, self.stop, approved=True, path=path)
        self.io.insert.assert_called_once()
        self.io.open_editor.assert_called_once()
        self.assertEqual(self.io.select.call_count, 2)  # second read validates the source
        self.io.transform.assert_called_once()
        self.assertEqual(path.read_text(encoding="utf-8"), OUTPUT)
        with self.assertRaises(Refused):
            self.rt.deliver(outcome.preview, self.stop, approved=True, path=self.folder / "copy2.txt")

    def test_inline_text_does_not_reach_cloud(self):
        self.cloud.return_value = {"source": "input", "steps": [3], "outputs": []}
        result = self.run_plan(INLINE)
        self.assertEqual(result.provider, "cloud")
        self.io.select.assert_not_called()
        self.io.transform.assert_called_once()
        self.assertEqual(self.io.transform.call_args.args[0], SOURCE)
        self.assertNotIn(SOURCE, json.dumps(self.cloud.call_args.args[0], ensure_ascii=False))
        self.assert_no_write()

    def test_serial_control_and_parallel_share_identical_graph_and_source(self):
        serial = self.run_plan(parallel=False)
        concurrent = self.run_plan(stamp=self.fence.issue())
        self.assertEqual(serial.preview.graph, concurrent.preview.graph)
        self.assertEqual(serial.preview.text, concurrent.preview.text)
        self.assertEqual(serial.preview.selection, concurrent.preview.selection)
        self.assertEqual(self.io.select.call_count, 2)
        self.assertEqual(self.io.transform.call_count, 2)
        self.assertEqual(self.cloud.call_count, 2)
        self.assert_no_write()

    def test_issued_once_and_no_delivery_after_invalidation(self):
        result = self.run_plan()
        other = Runtime(self.folder / "alternate.db", Adapter(555))
        with self.assertRaises(Refused):
            plan(
                other,
                ORIGINAL,
                self.stop,
                fence=self.fence,
                stamp=self.stamp,
                approved=True,
                cloud=lambda _: LETTER,
                local=lambda _: LETTER,
            )
        other.io.create.assert_not_called()
        self.fence.issue()
        with self.assertRaises(Refused):
            self.rt.deliver(result.preview, self.stop, approved=True, path=self.folder / "copy.txt")
        self.assert_no_write()

    def test_explicit_first_transform_starts_without_server_reply(self):
        entered, computed, overlap = Event(), Event(), Event()
        fallback = {"source": "input", "steps": [3], "outputs": []}

        def send(_):
            entered.set()
            if not computed.wait(1):
                raise AssertionError("the mandatory transform waited for the server")
            overlap.set()
            raise ConnectionError("offline")

        def process(text, _):
            self.assertTrue(entered.wait(1))
            self.assertEqual(text, SOURCE)
            computed.set()
            return OUTPUT

        self.io.transform.side_effect = process
        self.local.return_value = fallback
        result = self.run_plan(INLINE, cloud=send)
        self.assertTrue(overlap.is_set())
        self.assertEqual(result.provider, "local")
        self.assertEqual(result.preview.text, OUTPUT)
        self.io.transform.assert_called_once()
        self.assert_no_write()

    def test_indeterminate_transform_waits_for_proposal(self):
        ambiguous = parse("整理一下这段话，只预览。原文：" + SOURCE)
        self.assertEqual(ambiguous.required, (0,))
        after_reply, premature = Event(), Event()

        def send(_):
            premature.wait(0.10)
            after_reply.set()
            return {"source": "input", "steps": [6], "outputs": []}

        def process(*_):
            if not after_reply.is_set():
                premature.set()
            return OUTPUT

        self.io.transform.side_effect = process
        result = self.run_plan(ambiguous, cloud=send)
        self.assertEqual(result.provider, "cloud")
        self.assertFalse(premature.is_set())
        self.assertIn("润色", result.preview.graph.nodes[0].instruction)
        self.io.transform.assert_called_once()
        self.assert_no_write()

    def test_cloud_cannot_change_source_or_add_goal_or_rewrite_stamp(self):
        rejected = (
            dict(ANSWER, source="original"),
            dict(ANSWER, steps=[4, 3]),
            dict(ANSWER, steps=[True]),
            dict(ANSWER, outputs=[8]),
            dict(ANSWER, outputs=[8, 9, 9]),
            dict(ANSWER, steps=[4, 4]),
            dict(ANSWER, revision=0),
            dict(ANSWER, run="other"),
            dict(ANSWER, command="write"),
        )
        for response in rejected:
            with self.subTest(response=response):
                self.cloud.return_value = response
                self.io.select.reset_mock()
                self.io.transform.reset_mock()
                self.local.reset_mock()
                outcome = self.run_plan(stamp=self.fence.issue())
                self.assertEqual(outcome.provider, "local")
                self.local.assert_called_once()
                self.io.select.assert_called_once()
                self.io.transform.assert_called_once()
                self.assertEqual(outcome.preview.graph.scope, SELECT.scope)
                self.assert_no_write()

    def test_failed_local_read_never_starts_transform_or_delivery(self):
        self.io.select.side_effect = Refused("sample unavailable")
        with self.assertRaises(Refused):
            self.run_plan()
        self.io.select.assert_called_once()
        self.io.transform.assert_not_called()
        self.assertIsNone(self.rt.current)
        self.assert_no_write()

    def test_selection_changed_after_preview(self):
        outcome = self.run_plan()
        self.io.select.return_value = (self.io.window, TITLE, (11, 22), (20, 5, 6, 7), SOURCE)
        with self.assertRaises(Refused):
            self.rt.deliver(outcome.preview, self.stop, approved=True, path=self.folder / "copy.txt")
        self.assert_no_write()

    def test_revision_changed_during_last_selection_check(self):
        outcome = self.run_plan()

        def revoke():
            self.fence.issue()
            return self.io.select.return_value

        self.io.select.side_effect = revoke
        with self.assertRaises(Refused):
            self.rt.deliver(outcome.preview, self.stop, approved=True, path=self.folder / "stale.txt")
        self.assert_no_write()

    def test_revision_changed_during_gate_wait(self):
        preview = self.run_plan().preview

        def revoke(*args):
            self.fence.issue()
            snap = shot(1, RUN)
            return replace(snap, frame=replace(snap.frame, target=self.io.window, epoch=preview.run + ".1"))

        self.io.observe = Mock(side_effect=revoke)
        with self.assertRaises(Refused):
            self.rt.deliver(
                preview,
                self.stop,
                approved=True,
                path=self.folder / "after-wait.txt",
                gate=Gate(self.io.window, "Run"),
                timeout=1,
            )
        self.io.observe.assert_called_once()
        self.assert_no_write()

    def test_stop_during_prefix_cannot_create_a_usable_result(self):
        def stale_read():
            self.stop.set()
            return self.io.select.return_value

        self.io.select.side_effect = stale_read
        with self.assertRaises(Refused):
            self.run_plan()
        self.io.transform.assert_not_called()
        self.assertIsNone(self.rt.current)
        self.assert_no_write()

    def test_revision_change_during_local_fallback(self):
        self.cloud.side_effect = ConnectionError("offline")

        def obsolete(_request):
            self.fence.issue()
            return ANSWER.copy()

        self.local.side_effect = obsolete
        with self.assertRaises(Refused):
            self.run_plan()
        self.local.assert_called_once()
        self.io.transform.assert_not_called()
        self.assertIsNone(self.rt.current)
        self.assert_no_write()

    def test_change_during_last_transform_never_publishes_stale_draft(self):
        def obsolete(*_):
            self.fence.issue()
            return OUTPUT

        self.io.transform.side_effect = obsolete
        with self.assertRaises(Refused):
            self.run_plan()
        self.assertIsNone(self.rt.current)
        self.assert_no_write()

    def test_timeout_and_late_result_cannot_modify_next_run(self):
        entered, release, late = Event(), Event(), Event()

        def slow(_):
            entered.set()
            release.wait(3)
            late.set()
            return ANSWER.copy()

        self.cloud.side_effect = slow
        try:
            result = self.run_plan(timeout=0.08)
            self.assertTrue(entered.is_set())
            self.assertFalse(late.is_set())
            self.assertEqual(result.provider, "local")
            self.local.assert_called_once()
            self.io.select.assert_called_once()
            self.io.transform.assert_called_once()
            second = self.run_plan(ORIGINAL, stamp=self.fence.issue(), cloud=lambda _: LETTER.copy())
            self.assertEqual(second.provider, "cloud")
        finally:
            release.set()
        self.assertTrue(late.wait(2))
        self.assertIs(self.rt.current, second.preview)
        self.io.select.assert_called_once()
        self.io.transform.assert_called_once()
        self.io.create.assert_called_once()
        self.assert_no_write()

    def test_offline_cloud_required_never_substitutes_local(self):
        self.cloud.side_effect = ConnectionError("offline")
        with self.assertRaises(Refused):
            self.run_plan(require_cloud=True)
        self.cloud.assert_called_once()
        self.local.assert_not_called()
        self.io.transform.assert_not_called()
        self.assertIsNone(self.rt.current)
        self.assert_no_write()

    def test_offline_local_fallback_validated_before_draft(self):
        self.cloud.side_effect = ConnectionError("offline")
        self.local.return_value = dict(ANSWER, outputs=[])
        with self.assertRaises(Refused):
            self.run_plan()
        self.local.assert_called_once()
        self.io.transform.assert_not_called()
        self.assertIsNone(self.rt.current)
        self.assert_no_write()

    def test_foreground_exclusion_across_runtimes_and_paths(self):
        second = Runtime(self.folder / "other.db", Adapter(254))
        graph = compile_graph(ORIGINAL, LETTER)
        first_preview = self.rt.preview(graph, self.stop)
        second_preview = second.preview(graph, self.stop)
        entered, release = Event(), Event()

        def hold(*args):
            entered.set()
            if not release.wait(5):
                raise AssertionError("the contending delivery blocked too long")
            return Result("verified", "P0", "ok")

        self.io.insert.side_effect = hold
        with ThreadPoolExecutor(max_workers=2) as pool:
            first = pool.submit(self.rt.deliver, first_preview, self.stop, approved=True)
            try:
                self.assertTrue(entered.wait(2))
                concurrent = pool.submit(second.deliver, second_preview, self.stop, approved=True)
                with self.assertRaises(Refused):
                    concurrent.result(timeout=2)
                second.io.open_editor.assert_not_called()
                second.io.insert.assert_not_called()
                self.assertEqual(second.preview(graph, self.stop).text, OUTPUT)
            finally:
                release.set()
            first.result(timeout=2)
        second.deliver(second.preview(graph, self.stop), self.stop, approved=True)
        second.io.open_editor.assert_called_once()
        second.io.insert.assert_called_once()

    def test_foreground_blocks_nested_delivery_on_same_thread(self):
        second = Runtime(self.folder / "nested.db", Adapter(255))
        graph = compile_graph(ORIGINAL, LETTER)
        outer = self.rt.preview(graph, self.stop)
        nested = second.preview(graph, self.stop)
        denied = []

        def reenter(*args):
            try:
                second.deliver(nested, self.stop, approved=True)
            except Refused:
                denied.append(True)
            return Result("verified", "P0", "ok")

        self.io.insert.side_effect = reenter
        self.rt.deliver(outer, self.stop, approved=True)
        self.io.insert.assert_called_once()
        self.assertEqual(denied, [True])
        second.io.open_editor.assert_not_called()
        second.io.insert.assert_not_called()
        second.deliver(second.preview(graph, self.stop), self.stop, approved=True)
        second.io.insert.assert_called_once()
