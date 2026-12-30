import unittest

from read_card import group


class GroupTest(unittest.TestCase):
    def test_nearby(self):
        # One line fragmented into two boxes, a separate column and another row.
        rows = [{"box": b} for b in ((30, 32, 60, 55), (101, 30, 160, 55), (6, 31, 33, 56), (30, 70, 80, 90))]
        self.assertCountEqual(group(rows), [[2, 0], [1], [3]])


if __name__ == "__main__":
    unittest.main()
