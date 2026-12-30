"""Host-only tests. No network, browser or game required."""

import json
import re
import tempfile
import unittest
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import Mock, patch

try:
    import cv2
    import numpy as np
except ImportError as exc:
    raise unittest.SkipTest("use the isolated Arena environment with NumPy/OpenCV") from exc

import arena_host as ah
import stage


def _png(image):
    return cv2.imencode(".png", image)[1].tobytes()


def _report():
    return {
        "lang": "en",
        "role": "agent",
        "mode": "ladder",
        "initialLevel": 1,
        "complete": True,
        "passed": 3,
        "valid": 5,
        "average": 527,
        "rounds": [
            dict(
                {"pass": i <= 3},
                level=i,
                voided=False,
                score=527,
                role="agent",
                lang="en",
                mode="ladder",
            )
            for i in range(1, 6)
        ],
    }


def _panel():
    image = np.full((800, 1280, 3), [25, 14, 9], np.uint8)
    image[102:786, 390:890] = [44, 28, 19]
    image[120:152, 420:510] = 255
    return image


class ArenaHostTests(unittest.TestCase):
    def setUp(self):
        self.host = ah.ArenaHost(Path(__file__).parent)
        self.page = self.host.page = Mock()
        self.host._phase = "playing"

    def test_prompt_catalogue(self):
        prompts = json.loads(Path(__file__).with_name("arena_prompts.json").read_text("utf-8"))
        self.assertEqual(len(prompts), 13)
        self.assertEqual(tuple(prompts), ah.TASKS)
        for text in prompts.values():
            self.assertIn("Click Start once.", text)
            self.assertIn("Continuous", text)
            self.assertEqual(len(re.findall(r"(?m)^[1-4]\. ", text)), 4)
            self.assertNotRegex(text, r"(?i)\b[A-E][1-4]\b|challenge|sky[dD]ive|official-v")

    def test_fresh_setup_only_and_visible_failure(self):
        self.host._phase = "lobby"
        self.page.screenshot.return_value = _png(np.zeros((800, 1280, 3), np.uint8))
        with self.assertRaises(ValueError):
            self.host.prepare("../secret")
        with self.assertRaisesRegex(RuntimeError, "verify visible"):
            self.host.prepare("B2")
        with self.assertRaises(RuntimeError):
            self.host.start()
        with self.assertRaises(RuntimeError):
            self.host.grab()
        with self.assertRaises(ValueError):
            self.host.prepare("A1")

    def test_only_once_start(self):
        self.host._phase = "lobby"
        self.page.screenshot.return_value = _png(np.zeros((800, 1280, 3), np.uint8))
        with patch.object(ah, "_start_row", return_value=590):
            text = self.host.prepare("E4")
        self.assertIn("Drag in the main", text)
        self.page.mouse.wheel.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.host.move(100, 200)
        self.host.start()
        self.page.mouse.click.assert_called_with(632, 590)
        with self.assertRaises(RuntimeError):
            self.host.start()

    def test_input_boundary(self):
        for x, y in [(-1, 150), (0, 95), (1280, 120), (20, 800), (float("nan"), 400)]:
            with self.assertRaises(ValueError):
                self.host.click(x, y)
            with self.assertRaises(ValueError):
                self.host.move(x, y)
        for key in ["Control", "F5", "Control+w", "Alt+Tab", "Escape", "Meta", "Tab"]:
            with self.assertRaises(ValueError):
                self.host.press(key)
        self.page.mouse.click.assert_not_called()
        self.page.keyboard.press.assert_not_called()
        self.host.click(500, 410)
        self.host.press("ArrowUp")
        self.host.type_text("=SUM(F3:F5)")
        self.page.mouse.click.assert_called_once_with(500, 410)
        self.page.keyboard.press.assert_called_once_with("ArrowUp")
        with self.assertRaises(ValueError):
            self.host.type_text("data\n")

    def test_redaction_keeps_original_dimensions(self):
        image = np.full((800, 1280, 3), 255, np.uint8)
        image[20:41, 930:1016] = [255, 122, 154]
        self.page.screenshot.return_value = _png(image)
        out = ah._decode(self.host.grab())
        self.assertEqual(out.shape, image.shape)
        self.assertEqual(out[32, 36].max(), 0)
        self.assertEqual(out[652, 223].max(), 0)
        self.assertEqual(out[320, 618].min(), 255)
        raw = self.host.grab_image()
        self.assertEqual(raw.shape, image.shape)
        self.assertEqual(raw[:96].max(), 0)
        self.assertEqual(raw[624:680].max(), 0)
        self.assertEqual(raw[320, 618].min(), 255)
        with self.assertRaises(ValueError):
            self.host.click(1210, 650)

    def test_intermission_is_not_end(self):
        self.page.screenshot.return_value = _png(_panel())
        out = ah._decode(self.host.grab())
        self.assertEqual(out[130, 430].max(), 0)
        self.assertFalse(out.any())
        self.assertEqual(self.host.grab_image()[119:157, 396:882].max(), 0)
        self.assertTrue(self.host.intermission)
        self.assertFalse(self.host.finished)
        self.host.press("Enter")
        self.host.click(572, 410)
        self.page.mouse.click.assert_not_called()
        self.page.keyboard.press.assert_not_called()
        with self.assertRaises(RuntimeError):
            self.host.save_result(".")

    def test_terminal_release_is_only_for_a_known_press_and_is_idempotent(self):
        self.assertFalse(self.host.release_held())
        self.host.down()
        self.host._phase = "settled"
        self.assertTrue(self.host.release_held())
        self.assertFalse(self.host.release_held())
        self.page.mouse.up.assert_called_once()
        with self.assertRaises(RuntimeError):
            self.host.down()
        self.page.mouse.click.assert_not_called()

    def test_unknown_summary_heading_is_never_sent_to_policy(self):
        image = np.zeros((800, 1280, 3), np.uint8)
        image[143:163, 115:205] = 255
        image[116:136, 120:133] = 255
        image[400:450, 400:700] = 255
        self.page.screenshot.return_value = _png(image)
        for _ in range(4):
            self.assertFalse(self.host.grab_image().any())
            self.assertTrue(self.host.intermission)
            self.host.press("x")
        self.page.keyboard.press.assert_not_called()
        with self.assertRaisesRegex(RuntimeError, "unverified result"):
            self.host.grab_image()
        self.assertFalse(self.host.finished)
        self.page.mouse.click.assert_not_called()

    def test_result_is_terminal_and_rechecked(self):
        panel = _panel()
        panel[726:745, 780:850] = 255
        self.page.screenshot.return_value = _png(panel)
        self.assertIsNotNone(self.host.grab())  # no heading
        with patch.object(ah, "_report_button", return_value=(815, 735)):
            self.assertIsNone(self.host.grab())
        self.assertTrue(self.host.finished)
        self.assertIsNone(self.host.grab())
        with self.assertRaises(RuntimeError):
            self.host.press("Enter")
        with self.assertRaises(RuntimeError):
            self.host.save_result(".")
        self.page.mouse.click.assert_not_called()
        with tempfile.TemporaryDirectory() as folder:
            download = Mock()
            self.page.expect_download.return_value = nullcontext(download)
            download.value.save_as.side_effect = lambda path: path.write_text(json.dumps(_report()), encoding="utf-8")
            with patch.object(ah, "_report_button", return_value=(815, 735)):
                result = self.host.save_result(folder)
            self.assertEqual(result["average"], 527)
            self.assertNotIn("rounds", result)
            self.assertTrue((Path(folder) / "result.png").exists())
            self.assertTrue((Path(folder) / "result.json").exists())
            with self.assertRaises(RuntimeError):
                self.host.save_result(folder)

    def test_invalid_and_partial_reports_never_count(self):
        for key, value in [
            ("role", "human"),
            ("complete", False),
            ("lang", "zh"),
            ("mode", "single"),
            ("initialLevel", 2),
            ("valid", 4),
            ("average", True),
            ("average", -1),
            ("average", 1001),
            ("average", 526),
            ("passed", 1),
            ("rounds", []),
        ]:
            with self.assertRaises(ValueError):
                ah._summary({**_report(), key: value})
        report = _report()
        report["rounds"][0]["voided"] = True
        with self.assertRaises(ValueError):
            ah._summary(report)

    def test_ten_round_format_uses_points_total(self):
        report = {
            "player": {"type": "agent"},
            "mode": "ladder",
            "endedAt": "done",
            "score": 900,
            "summary": {"score": 900, "max": 1000, "rounds": 10, "correct": 10},
            "rounds": [{"level": i // 2 + 1, "correct": True, "points": 90} for i in range(10)],
        }
        self.assertEqual(ah._summary(report, ten_rounds=True)["average"], 900)
        with self.assertRaises(ValueError):
            ah._summary(report)
        report["rounds"][0]["points"] = 65
        with self.assertRaises(ValueError):
            ah._summary(report, ten_rounds=True)

    def test_stage_is_allowlisted_and_never_overwrites(self):
        self.assertEqual(len(stage.BLOBS), 36)
        self.assertIn("voice/en.js", stage.BLOBS)
        self.assertFalse(any(k.endswith(".mp3") for k in stage.BLOBS))
        with tempfile.TemporaryDirectory() as folder:
            root = Path(folder)
            source, destination = root / "source", root / "stage"
            source.mkdir()
            with patch.object(stage, "BLOBS", {"index.html": stage._blob(b"public")}):
                self.assertEqual(stage.verify(source)["missing"], ["index.html"])
                (source / "index.html").write_bytes(b"wrong")
                self.assertEqual(stage.verify(source)["mismatched"], ["index.html"])
                with self.assertRaises(ValueError):
                    stage.install(source, destination)
                self.assertFalse(destination.exists())
                (source / "index.html").write_bytes(b"public")
                (source / "other.mp3").write_bytes(b"exclude")
                stage.install(source, destination)
                self.assertTrue(stage.verify(destination)["ok"])
                self.assertFalse((destination / "other.mp3").exists())
                with self.assertRaises(ValueError):
                    stage.install(source, destination)
