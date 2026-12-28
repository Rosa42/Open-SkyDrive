from pathlib import Path
from tempfile import TemporaryDirectory
from unittest import TestCase
from unittest.mock import Mock, patch

import local_guides as guides
import notepad_story as story
from local_llama import LocalError
from screen_control.core import Refused, Journal, Window

TASK = "打开一个记事本，然后帮我写一个小故事"
BODY = "夜里，一只小猫路过海边，捡起一颗星星。它把星星放在窗边，从此每晚都有迷路的船循着灯光找到家。"


class StoryTests(TestCase):
    def test_whole_intent_and_local_only(self):
        reply = {"choices": [{"finish_reason": "stop", "message": {"content": BODY}}]}
        with (
            patch("local_llama.ensure_server"),
            patch("local_llama.request", return_value=reply) as request,
            patch.object(guides, "infer", side_effect=AssertionError),
            patch("subprocess.Popen") as launch,
        ):
            _, steps = guides.plan(TASK)
            self.assertEqual(steps, (story.Draft(BODY),))
            self.assertEqual(request.call_count, 1)
            launch.assert_not_called()
            for invalid in (
                "不要打开记事本写一个故事",
                TASK + "，然后发邮件",
                TASK + "并打开百度",
                "打开记事本，别写小故事",
            ):
                with self.assertRaises(LocalError):
                    guides.plan(invalid)
            self.assertEqual(request.call_count, 1)
            self.assertNotIn("写故事", guides.ACTIONS)

    def test_bad_response_is_not_an_action(self):
        for reason, body in (
            ("length", BODY),
            ("stop", ""),
            ("stop", "写 " * 150),
            ("stop", BODY + "\x00"),
            ("stop", "hello"),
        ):
            with (
                patch("local_llama.ensure_server"),
                patch(
                    "local_llama.request",
                    return_value={"choices": [{"finish_reason": reason, "message": {"content": body}}]},
                ),
                self.assertRaises(LocalError),
            ):
                guides.plan(TASK)

    def test_old_or_ambiguous_editor(self):
        old = {(11, 1)}
        self.assertIsNone(story.new_editor(old, old))
        self.assertEqual(story.new_editor(old, old | {(11, 2)}), (11, 2))
        with self.assertRaises(Refused):
            story.new_editor(old, {(1, 2), (3, 4)})

    def test_preview_decline_and_cancel_during_confirmation_never_launch(self):
        from pill_local_ui import LocalPanel, messagebox

        panel = Mock(record=None, serial=5)
        draft = story.Draft(BODY)

        def cancel_and_accept(*args, **kwargs):
            panel.serial += 1
            return True

        with (
            patch.object(messagebox, "showinfo") as preview,
            patch.object(messagebox, "askyesno", return_value=False) as consent,
            patch("pill_local_ui.threading.Thread") as worker,
        ):
            LocalPanel.offer_story(panel, 5, draft, False)
            preview.assert_called_once()
            consent.assert_not_called()
            LocalPanel.offer_story(panel, 5, draft, True)
            consent.assert_called_once()
            consent.side_effect = cancel_and_accept
            LocalPanel.offer_story(panel, 5, draft, True)
            worker.assert_not_called()

    def test_no_writing_if_user_begins_typing_or_switches_tabs(self):
        import win32gui as gui

        w = Window(11, 2, 3, "Notepad")
        with (
            patch("screen_control.windows.check"),
            patch("pill_focus.owner", return_value=2),
            patch.object(gui, "GetAncestor", return_value=11),
            patch.object(gui, "GetClassName", return_value="RichEditD2DPT"),
            patch.object(gui, "IsWindowVisible", return_value=True),
            patch.object(gui, "IsWindowEnabled", return_value=True),
            patch.object(gui, "GetWindowLong", return_value=0),
            patch("screen_control.windows.receiver", return_value=6) as focused,
            patch.object(gui, "SendMessage", return_value=1) as length,
            patch("screen_control.windows.native_text") as read,
        ):
            with self.assertRaises(Refused):
                story.guard_page(w, 5)
            length.assert_not_called()
            focused.return_value = 5
            with self.assertRaises(Refused):
                story.guard_page(w, 5)
            length.assert_called_once_with(5, 14, 0, 0)
            read.assert_not_called()

    def test_stopped_focus_loss_and_uncertain_write(self):
        with TemporaryDirectory() as temp:
            log = Journal(Path(temp) / "demo.db")
            w = Window(11, 2, 3, "Notepad")
            send = Mock()
            verify = Mock(return_value=False)
            guard = Mock(side_effect=[None, Refused("focus")])
            factory = Mock(return_value=("P0", guard, send, verify))
            with patch.object(story, "prepare", factory):
                self.assertEqual(story.write(log, w, 5, BODY, lambda: True).status, "blocked")
                self.assertEqual(story.write(log, w, 5, BODY, lambda: False).status, "blocked")
                send.assert_not_called()
                guard.side_effect = None
                self.assertEqual(story.write(log, w, 5, BODY, lambda: False).status, "unknown")
                self.assertEqual(story.write(log, w, 5, BODY, lambda: False).status, "blocked")
                send.assert_called_once()
                self.assertNotIn(BODY.encode(), log.path.read_bytes())
