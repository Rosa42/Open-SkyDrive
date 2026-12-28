"""Windows-only diagnostic tests. Never send real keyboard input."""

import json
from pathlib import Path
import tempfile
import unittest
from unittest.mock import patch

import pill_focus
import pill_trace as trace
from freefall.act.events import OSEvent


class TraceTests(unittest.TestCase):
    def setUp(self):
        directory = tempfile.TemporaryDirectory()
        self.addCleanup(directory.cleanup)
        self.path = Path(directory.name) / "trace.jsonl"
        self.enterContext(patch.object(trace, "_path", self.path))
        self.enterContext(patch.object(pill_focus, "external", return_value=True))
        self.backend = pill_focus.guarded_backend(100)
        self.send = self.enterContext(patch.object(self.backend._user32, "SendInput", side_effect=lambda n, *_: n))
        self.state = dict(hwnd=5, pid=0, child=7, control=1)

    def test_same_window_different_control(self):
        def snapshot():
            return dict(self.state, control=2 if self.send.call_count >= 9 else 1)

        with patch.object(trace, "focus", side_effect=snapshot):
            with self.assertRaises(PermissionError):
                self.backend.post(OSEvent("unicode", text="secret-input-123456"))
            self.assertEqual(self.send.call_count, 9)
            self.backend.post(OSEvent("key_up", key="return"))
            self.assertEqual(self.send.call_count, 10)
        raw = self.path.read_text(encoding="utf8")
        self.assertNotIn("secret", raw)
        self.assertNotIn("return", raw)
        block = next(row for row in map(json.loads, raw.splitlines()) if row["event"] == "input.blocked")
        self.assertEqual((block["sent"], block["before"]["control"], block["after"]["control"]), (9, 1, 2))

    def test_change_between_chunks(self):
        with patch.object(trace, "focus", return_value=self.state):
            self.backend.post(OSEvent("unicode", text="abc"))
        with patch.object(trace, "focus", return_value=dict(self.state, hwnd=6)):
            with self.assertRaises(PermissionError):
                self.backend.post(OSEvent("unicode", text="def"))
        self.assertEqual(self.send.call_count, 3)

    def test_stable_focus(self):
        with patch.object(trace, "focus", return_value=self.state):
            self.backend.post(OSEvent("unicode", text="中a😊"))
        self.assertEqual(self.send.call_count, 3)

    def test_return_must_stay_in_the_control_that_received_text(self):
        with patch.object(trace, "focus", return_value=self.state):
            self.backend.post(OSEvent("unicode", text="abc"))
        with patch.object(trace, "focus", return_value=dict(self.state, control=2)):
            with self.assertRaises(PermissionError):
                self.backend.post(OSEvent("key_down", key="return"))
            self.assertEqual(self.send.call_count, 3)
            self.backend.post(OSEvent("key_up", key="return"))
            self.assertEqual(self.send.call_count, 4)

    def test_return_with_unchanged_focus(self):
        with patch.object(trace, "focus", return_value=self.state):
            self.backend.post(OSEvent("unicode", text="abc"))
            self.backend.post(OSEvent("key_down", key="return"))
            self.backend.post(OSEvent("key_up", key="return"))
        self.assertEqual(self.send.call_count, 5)

    def click_twice(self, second_window, interval):
        with (
            patch.object(trace, "focus", return_value=self.state),
            patch.object(pill_focus, "owner", return_value=999999),
            patch.object(pill_focus.api, "WindowFromPoint", side_effect=[21, second_window]),
            patch.object(pill_focus.api, "GetDoubleClickTime", return_value=500),
            patch.object(pill_focus, "monotonic", side_effect=[0, interval]),
        ):
            for i in (1, 2):
                self.backend.post(OSEvent("mouse_down", 10, 20, click_state=i))
                self.backend.post(OSEvent("mouse_up", 10, 20, click_state=i))

    def test_second_click_rejects_dialog_in_same_process(self):
        with self.assertRaises(PermissionError):
            self.click_twice(22, 0.01)
        self.assertEqual(self.send.call_count, 2)

    def test_second_click_rejects_expired_interval(self):
        with self.assertRaises(PermissionError):
            self.click_twice(21, 0.6)
        self.assertEqual(self.send.call_count, 2)

    def test_double_click_same_window(self):
        self.click_twice(21, 0.01)
        self.assertEqual(self.send.call_count, 4)


if __name__ == "__main__":
    unittest.main()
