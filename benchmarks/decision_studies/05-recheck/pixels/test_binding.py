import unittest

from binding import Frame, recover


def frame(t, rev="REV 86", rule="FIXED", rows=("SKY TO JOAN", "SUN TO KIM", "BAY TO RUBY")):
    return Frame(t, tuple((text, 0.99) for text in (rev, rule, *rows)))


def folded(t, **kwargs):
    return frame(t, rows=("HIDDEN", "NAME JOAN", "NAME KIM", "NAME RUBY"), **kwargs)


class BindingTest(unittest.TestCase):
    def decide(self, a, b, mode="contract", rule="FIXED"):
        return recover((frame(1, rule=rule), frame(2, rule=rule)), (a, b), 3, "BAY", mode)

    def test_fresh_or_public_contract(self):
        self.assertEqual(self.decide(frame(4), frame(5), "reread"), "RUBY")
        self.assertEqual(self.decide(folded(4), folded(5)), "RUBY")
        self.assertIsNone(self.decide(folded(4), folded(5), "reread"))
        self.assertIsNone(self.decide(folded(4, rule="OPEN"), folded(5, rule="OPEN"), rule="OPEN"))

    def test_bad_history(self):
        for a, b in ((2, 4), (4, 4), (5, 4), (3, 5)):
            self.assertIsNone(self.decide(frame(a), frame(b)))
        self.assertIsNone(self.decide(frame(4), folded(5)))
        self.assertIsNone(self.decide(folded(4), folded(5, rule="OPEN")))

    def test_bad_table(self):
        for rows in (
            ("SKY TO JOAN", "SUN TO KIM"),
            ("SKY TO JOAN", "SUN TO KIM", "SUN TO RUBY"),
            ("SKY TO JOAN", "SUN TO KIM", "BAY TO JOAN"),
            ("SKY TO KIM", "SUN TO JOAN", "BAY TO RUBY"),
        ):
            self.assertIsNone(self.decide(frame(4, rows=rows), frame(5, rows=rows)))
        self.assertIsNone(self.decide(frame(4, rev="REV 87"), frame(5, rev="REV 87")))
        self.assertIsNone(self.decide(frame(4, rev=""), frame(5, rev="")))
        self.assertIsNone(self.decide(Frame(4, (("REV 86", 0.3), *frame(4).lines[1:])), frame(5)))


if __name__ == "__main__":
    unittest.main()
