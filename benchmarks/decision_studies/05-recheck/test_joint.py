import unittest
from types import SimpleNamespace

from binding import Frame
from joint import evidence, qualify, message


def frame(at, binding="LIME TO BOB"):
    return Frame(at, tuple((s, 1.0) for s in ("REV 8", "FIXED", "FOX TO AMY", "SEA TO JAY", binding)))


class JointTests(unittest.TestCase):
    def test_independent_evidence(self):
        before = (frame(-3), frame(-1))
        self.assertEqual(evidence(before, (frame(40), frame(100)), "LIME"), "BOB")
        for after in (
            (frame(40), frame(40)),
            (frame(40), frame(100, "LIME TO ALAN")),
            (frame(-2), frame(100)),
            (frame(40, "LIME TO ALAN"), frame(100, "LIME TO ALAN")),
        ):
            self.assertIsNone(evidence(before, after, "LIME"))

    def test_can_never_release_predicted_text(self):
        yes = SimpleNamespace(choice="confirm", needs_review=False)
        planned = message("SEA", "JAY")
        for actual in (None, message("FOX", "AMY"), message("SEA", "JANE")):
            self.assertFalse(qualify(planned, actual, yes, 210, 240, None))
        self.assertFalse(qualify(planned, planned, yes, 126, 240, 125))
        self.assertFalse(qualify(planned, planned, yes, 241, 240, None))
        self.assertFalse(qualify(planned, planned, None, 160, 240, None))
        self.assertTrue(qualify(planned, planned, yes, 240, 240, None))
        for choice, review in (("wait", False), ("confirm", True)):
            self.assertFalse(
                qualify(planned, planned, SimpleNamespace(choice=choice, needs_review=review), 135, 240, None)
            )
