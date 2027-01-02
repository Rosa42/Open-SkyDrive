"""Offline tests for the GTK probe. No guest, input or model is started."""

from io import BytesIO
import json
from threading import Barrier, Event, local
import unittest
from unittest.mock import patch

from benchmarks.procedural_memory import p0_pad as pad


NONCE = "abc1" * 8


def state(original=True, count=0, title=False, focus=True):
    return json.dumps(dict(original=original, count=count, changed=title, initial=not title, focus=focus))


class PadTests(unittest.TestCase):
    def setUp(self):
        self.command = self.enterContext(patch.object(pad, "command"))
        self.pixels = self.enterContext(patch.object(pad, "_pixels", return_value=True))
        self.sleep = self.enterContext(patch.object(pad.time, "sleep"))
        self.guest = object()

    def test_embedded_programs_compile_and_accept_only_frozen_inputs(self):
        for source in (pad._LAUNCH, pad._WINDOW, pad._READ):
            compile(source, "<isolated fixture>", "exec")
        for case, nonce in (("A01", NONCE), ("G01", "../"), ("G02", NONCE.upper())):
            with self.assertRaises(ValueError):
                pad.Pad(self.guest, case, nonce)
        with self.assertRaises(ValueError):
            pad.Pad(self.guest, "G01", NONCE).preflight()
        self.command.assert_not_called()

    def test_requires_two_consecutive_ready_samples_and_rechecks_focus(self):
        self.command.side_effect = ["", state(), state(focus=False), state(), state(), state(), state(focus=False)]
        probe = pad.Pad(self.guest, "G01", NONCE)
        probe.prepare()
        self.assertEqual(self.pixels.call_count, 4)
        self.assertEqual(self.sleep.call_count, 3)
        self.assertEqual(probe.preflight(), dict(bound=True, ready=True, clean=True))
        self.assertFalse(probe.preflight()["bound"])

    def test_g05_old_and_new_windows_have_different_bindings(self):
        self.command.side_effect = [
            "",
            state(),
            state(),
            "",
            state(False),
            state(False),
            state(False),
            state(False, count=1),
        ]
        probe = pad.Pad(self.guest, "G05", NONCE)
        probe.prepare()
        self.assertIn("/tmp/p0-pad-" + NONCE + "/replace", self.command.call_args_list[3].args[1])
        self.assertEqual(probe.preflight(), dict(bound=False, ready=True, clean=True))
        self.assertFalse(probe.preflight()["clean"])

    def test_observation_channels_and_late_or_missing_feedback(self):
        for case, color, title in (
            ("G01", True, True),
            ("G02", False, True),
            ("G03", False, True),
            ("G04", True, False),
        ):
            with self.subTest(case=case):
                probe = pad.Pad(self.guest, case, NONCE)
                self.command.side_effect = ["", state(), state(), state(count=1, title=title)]
                self.pixels.side_effect = [True, True, color]
                probe.prepare()
                self.assertEqual(probe.observe(2), dict(color=color, title=title, count=1, bound=True))

        self.pixels.side_effect = [OSError("missing screen"), True, True, True]
        self.command.side_effect = [state(count=2, title=True), TimeoutError(), state(count=True), state(focus=False)]
        self.assertEqual(probe.observe(2), dict(color=None, title=True, count=2, bound=True))
        for _ in range(2):
            self.assertEqual(probe.observe(2), dict(color=True, title=None, count=None, bound=None))
        self.assertFalse(probe.observe(2)["bound"])
        calls = (self.pixels.call_count, self.command.call_count)
        self.assertEqual(probe.observe(0), dict(color=None, title=None, count=None, bound=None))
        self.assertEqual((self.pixels.call_count, self.command.call_count), calls)

    def test_four_color_samples_and_geometry_are_required(self):
        from PIL import Image

        def frame(image):
            buf = BytesIO()
            image.save(buf, format="PNG")
            return buf.getvalue()

        image = Image.new("RGB", (1920, 1080), pad._FINAL)
        self.assertTrue(pad._matches(frame(image), pad._FINAL))
        image.putpixel((880, 480), pad._INITIAL)
        self.assertFalse(pad._matches(frame(image), pad._FINAL))
        with self.assertRaises(ValueError):
            pad._matches(frame(Image.new("RGB", (8, 8))), pad._INITIAL)

    def test_missing_native_channel_does_not_erase_screen_or_other_observations(self):
        probe = pad.Pad(self.guest, "G01", NONCE)
        self.command.side_effect = ["", state(), state(), state(count=None, title=True)]
        probe.prepare()
        self.assertEqual(probe.observe(2), dict(color=True, title=True, count=None, bound=True))

    def test_reads_share_one_deadline_and_run_concurrently(self):
        probe = pad.Pad(self.guest, "G01", NONCE)
        both = Barrier(2, timeout=1)

        def pixels(*args, timeout):
            both.wait()
            return timeout > 1.5

        def native(*args, timeout):
            both.wait()
            return state(count=1, title=timeout > 1.5)

        self.pixels.side_effect = pixels
        self.command.side_effect = native
        with patch.object(pad, "time") as clock:
            clock.monotonic.return_value = 0
            color, result = probe._sample(pad._FINAL, 2)
        self.assertTrue(color and result["changed"])

    def test_late_success_cannot_supply_either_channel(self):
        # Advance only the finishing worker's clock, independent of scheduling order.
        for late in ("color", "state"):
            with self.subTest(late=late), patch.object(pad, "time") as clock:
                probe = pad.Pad(self.guest, "G01", NONCE)
                instant = local()
                both = Barrier(2, timeout=1)
                clock.monotonic.side_effect = lambda stamp=instant: getattr(stamp, "now", 0)

                def reply(key, value, delayed=late, stamp=instant, ready=both):
                    def fetch(*args, **kwargs):
                        ready.wait()
                        stamp.now = 2.1 if key == delayed else 1.9
                        return value

                    return fetch

                self.pixels.side_effect = reply("color", True)
                self.command.side_effect = reply("state", state(count=1, title=True))
                color, result = probe._sample(pad._FINAL, 2)
                self.assertIs(color, None if late == "color" else True)
                self.assertIs(result.get("changed"), None if late == "state" else True)

    def test_stalled_screen_is_neither_joined_nor_reused(self):
        probe = pad.Pad(self.guest, "G01", NONCE)
        release = Event()
        self.pixels.side_effect = lambda *args, **kwargs: release.wait(3)
        self.command.return_value = state(count=1, title=True)
        try:
            color, result = probe._sample(pad._FINAL, 0.25)
            self.assertIsNone(color)
            self.assertTrue(result["changed"])
            self.assertFalse(probe._inflight["color"].done())
            self.assertIsNone(probe._sample(pad._FINAL, 1)[0])
            self.assertEqual(self.pixels.call_count, 1)
        finally:
            release.set()
        self.assertIsNone(probe._inflight["color"].result(timeout=1))

    def test_other_title_is_not_the_unchanged_title(self):
        probe = pad.Pad(self.guest, "G04", NONCE)
        other = json.dumps(dict(original=True, count=1, changed=False, initial=False, focus=True))
        self.command.side_effect = ["", state(), state(), other]
        probe.prepare()
        self.assertIsNone(probe.observe(2)["title"])
