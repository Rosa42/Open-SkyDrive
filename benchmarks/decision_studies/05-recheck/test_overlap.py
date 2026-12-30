import unittest

from scenes import build
from test_memory import fixture, interrupt, event, form, voice
from overlap import conditional, start_points, clock


class OverlapTests(unittest.TestCase):
    def test_no_carry_across_speech(self):
        m = fixture()
        m.push([voice(60, "onset", 2, 1)])
        self.assertIsNone(conditional(m))
        m.push([voice(80, "final", 2, 2, "")])
        self.assertIsNone(conditional(m))

    def test_identity_and_card(self):
        m = fixture()
        interrupt(m)
        a = conditional(m)
        self.assertIsNotNone(a)
        m.push([form(90)])
        self.assertEqual(conditional(m), a)
        m.push([event(95, "ocr", ("v2", (("a", "z"),)))])
        self.assertNotEqual(conditional(m), a)

    def test_delayed_table(self):
        for case, mode, start in (
            ("ocr_after", "split", 342),
            ("returned", "split", 302),
            ("returned", "clear", None),
            ("shown_again", "clear", 508),
            ("blank", "split", None),
            ("batch_stop", "split", None),
        ):
            with self.subTest(case=case, mode=mode):
                pre = start_points(build("editor", case).batches, mode)
                self.assertEqual(pre[-1][0] if pre else None, start)
                if case == "ocr_after":
                    self.assertEqual([t for t, _ in pre], [302, 342])

    def test_actual_clock(self):
        self.assertEqual(clock(302, 470, 130, 3), 473)
        self.assertEqual(clock(470, 470, 130, 3), 603)
        self.assertEqual(clock(302, 434, 174, 3), 479)
        self.assertEqual(clock(302, 470, 130, 3, match=False), 603)
