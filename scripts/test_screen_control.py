"""Offline tests, with no real desktop capture or input injection."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
from pathlib import Path
import sqlite3
import tempfile
import time
import unittest
from unittest.mock import Mock, patch

from PIL import Image

from screen_control.core import Frame, Journal, Refused, Request, Window, check_patch, execute, match_ocr, validate
from screen_control import windows
from screen_control.worker import dispatch, suggest


class ScreenTests(unittest.TestCase):
    def setUp(self):
        tmp = tempfile.TemporaryDirectory()
        self.addCleanup(tmp.cleanup)
        self.db = Journal(Path(tmp.name) / "test.sqlite")
        self.w = Window(12, 42, 111, "Fixture")
        self.req = Request(self.w, "type", text="Do not store this")
        self.frame = Frame(self.w, (-1100, 20, -700, 320), "a", 1, time.monotonic(), Image.new("RGB", (400, 300)))
        self.send = Mock()
        self.guard = Mock()

    def perform(self, verify=None):
        return execute(self.req, self.db, lambda: ("P2", self.guard, self.send, verify), lambda: False)

    def test_t01_success_requires_readback_and_redacts(self):
        self.assertEqual(self.perform(lambda: True).status, "verified")
        self.assertIsNone(self.db.pending(self.w))
        self.assertNotIn(self.req.text.encode(), self.db.path.read_bytes())
        self.assertNotIn(self.req.text, repr(self.req))

    def test_t02_negative_origin_scaled_window(self):
        pt = self.frame.point(185, 120, 200, 150)
        self.assertEqual(self.frame.screen(pt), (-730, 260))
        for outside in [(-1, 0), (400, 299), (200, 300)]:
            with self.assertRaises(Refused):
                self.frame.screen(outside)
        with self.assertRaises(Refused):
            replace(self.frame, rect=(0, 0, 300, 300)).screen(pt)

    def test_t03_ocr_exact_and_unambiguous(self):
        one = dict(text="按钮", box=[15, 10, 25, 22], confidence=0.97)
        self.assertEqual(match_ocr([one], "按钮"), (20, 16))
        for invalid in [
            [],
            [one, one],
            [dict(one, text="按钮1")],
            [dict(one, confidence=0.72)],
            [dict(one, box=[8, 4, 1, 3])],
        ]:
            with self.assertRaises(Refused):
                match_ocr(invalid, "按钮")

    def test_t03_suggestion_uses_ocr_only_before_dispatch(self):
        with (
            patch("screen_control.worker.Worker.call", return_value=("P0", "")) as call,
            patch("screen_control.worker.locate", return_value=(15, 16)) as ocr,
        ):
            self.assertEqual(suggest(self.frame, "目标"), ("P0", None))
            call.return_value = ("", "多个同名控件")
            with self.assertRaises(Refused):
                suggest(self.frame, "目标")
            ocr.assert_not_called()
            call.side_effect = TimeoutError()
            self.assertEqual(suggest(self.frame, "目标"), ("P2", (15, 16)))
            ocr.assert_called_once()

    def test_t03_icon_advisory_only(self):
        from screen_control.icons import hint
        from PIL import ImageDraw

        self.assertEqual(hint(self.frame, (50, 50)), "无法区分")
        ImageDraw.Draw(self.frame.image).line((43, 50, 56, 50), fill="white", width=2)
        self.assertEqual(hint(self.frame, (50, 50)), "横线")

    def test_t03_changed_region_and_wrong_screen(self):
        f = self.frame
        other = replace(f, image=f.image.copy())
        other.image.putpixel((150, 120), (88, 88, 88))
        check_patch(f, other, (300, 60))
        for stale in [
            other,
            replace(f, rect=(0, 0, 400, 300)),
            replace(f, desktop=True),
            replace(f, target=replace(self.w, pid=12)),
        ]:
            with self.assertRaises(Refused):
                check_patch(f, stale, (151, 120))

    def test_t03_foreign_overlay_is_not_clicked(self):
        with (
            patch.object(windows.gui, "WindowFromPoint", return_value=222),
            patch.object(windows.gui, "GetAncestor", return_value=13),
        ):
            with self.assertRaises(Refused):
                windows.hit(self.w, (11, 12))

    def test_t04_guard_after_registration(self):
        self.guard.side_effect = [None, Refused("lost focus")]
        self.assertEqual(self.perform().status, "blocked")
        self.send.assert_not_called()
        self.assertIsNone(self.db.pending(self.w))

    def test_t04_return_is_separate_intent(self):
        for bad in ("", "ok\n", "yes\t", "x" * 257):
            with self.assertRaises(Refused):
                validate(replace(self.req, text=bad))
        validate(Request(self.w, "return"))

    def test_t04_stop_between_claim_and_send(self):
        stopped = Mock(side_effect=[False, True])
        result = execute(self.req, self.db, lambda: ("P0", self.guard, self.send, None), stopped)
        self.assertEqual(result.status, "blocked")
        self.send.assert_not_called()

    def test_t05_timeout_no_retry_and_late_response(self):
        self.send.side_effect = TimeoutError()
        self.assertEqual(self.perform().status, "unknown")
        self.assertFalse(self.db.finish(self.req.action_id, "verified", 1))
        self.assertEqual(self.perform().status, "blocked")
        self.send.assert_called_once()
        self.assertTrue(self.db.reviewed(self.w, self.req.action_id))
        self.assertEqual(self.perform().status, "blocked")

    def test_t05_crashed_worker(self):
        self.db.claim(self.req, "P1")
        with patch("screen_control.worker.Worker.call", side_effect=TimeoutError):
            result = dispatch(self.db.path, self.req, None, "a", None, None)
        self.assertEqual(result.status, "unknown")
        self.assertEqual(self.db.pending(self.w)[2], "unknown")

    def test_t06_wrong_epoch_or_stale_frame(self):
        self.frame.fresh(self.w, "a")
        for bad in [
            replace(self.frame, taken=time.monotonic() - 4),
            replace(self.frame, epoch="b"),
            replace(self.frame, target=replace(self.w, started=112)),
        ]:
            with self.assertRaises(Refused):
                bad.fresh(self.w, "a")

    def test_t07_registered_only_once(self):
        with ThreadPoolExecutor(6) as pool:
            statuses = list(pool.map(lambda _: self.perform().status, range(6)))
        self.assertEqual(statuses.count("sent"), 1)
        self.send.assert_called_once()

    def test_t07_pending_persists_across_restart(self):
        self.db.claim(self.req, "P2")
        other = Journal(self.db.path)
        with self.assertRaises(Refused):
            other.claim(Request(self.w, "return"), "P2")
        self.assertFalse(other.reviewed(replace(self.w, pid=9), self.req.action_id))
        self.assertEqual(other.pending(self.w)[0], self.req.action_id)
        self.assertTrue(other.reviewed(self.w, self.req.action_id))
        other.claim(Request(self.w, "return"), "P2")

    def test_t07_fail_closed_on_disk_error(self):
        with patch.object(self.db, "claim", side_effect=sqlite3.OperationalError()):
            self.assertEqual(self.perform().status, "blocked")
        self.send.assert_not_called()


if __name__ == "__main__":
    unittest.main()
