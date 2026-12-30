import unittest
import numpy as np
from reuse import same_text


class PixelTests(unittest.TestCase):
    def test_exact_translation_and_equality(self):
        a = np.full((50, 90, 3), 235, dtype=np.uint8)
        a[9:14, 21:27] = 20
        b = np.full_like(a, 235)
        b[31:36, 26:32] = 20
        self.assertTrue(same_text(a, b))
        self.assertTrue(same_text(a, a.copy()))
        for y, x in ((0, 4), (9, 21), (33, 26), (3, 12), (38, 26)):
            c = b.copy()
            c[y, x, 2] += 1
            self.assertFalse(same_text(a, c), (y, x))
        self.assertFalse(same_text(a, b[1:]))
        self.assertFalse(same_text(a, np.zeros_like(a)))
