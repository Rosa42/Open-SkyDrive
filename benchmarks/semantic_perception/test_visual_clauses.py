"""Synthetic, palette-independent callout tests. No recognizer or model."""

from copy import deepcopy
import json
import unittest

import cv2 as cv
import numpy as np

from freefall.perception.visual_clauses import observe_clauses


def sample(*, arrow=True, gap=4, strike=True):
    image = np.full((340, 640, 3), 18, np.uint8)
    paper = (225, 225, 225)
    cv.rectangle(image, (80, 85), (460, 165), paper, -1)
    if arrow:
        y = 165 + gap
        cv.fillConvexPoly(image, np.array([(198, y), (228, y), (213, y + 17)]), paper)
    cv.circle(image, (213, 225), 35, (78, 196, 178), -1)
    cv.rectangle(image, (103, 101), (166, 149), (66, 55, 134), -1)
    cv.putText(image, "ABC", (180, 135), cv.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2)
    cv.putText(image, "104", (273, 135), cv.FONT_HERSHEY_SIMPLEX, 1, (20, 20, 20), 2)
    cv.circle(image, (388, 124), 22, (27, 77, 171), -1)
    if strike:
        cv.line(image, (267, 132), (338, 114), (70, 70, 210), 3)
    labels = [dict(text="ABC", box=(179, 109, 248, 139)), dict(text="104", box=(273, 108, 334, 139))]
    symbols = [(178, 190, 248, 260), (366, 102, 410, 146)]
    return image, labels, symbols


class VisualClauses(unittest.TestCase):
    def test_order_pointer_color_stroke_and_input_integrity(self):
        image, labels, boxes = sample()
        original = image.copy()
        old = deepcopy(labels)
        result = observe_clauses(image, {"objects": labels[::-1]}, boxes)
        self.assertEqual(result["status"], "observed")
        (clause,) = result["clauses"]
        self.assertEqual(clause["kind"], "bubble")
        self.assertEqual(clause["subject"], boxes[0])
        self.assertFalse(clause["missing"] or clause["ambiguous"])
        parts = clause["fragments"]
        self.assertEqual([p["kind"] for p in parts], ["tag", "text", "number", "symbol"])
        self.assertEqual([p["text"] for p in parts], ["", "ABC", "104", ""])
        self.assertEqual(parts[0]["bgr"], [66, 55, 134])
        self.assertGreaterEqual(parts[2]["stroke"]["coverage"], 0.75)
        self.assertEqual(parts[3]["box"], boxes[1])
        self.assertTrue(np.array_equal(image, original))
        self.assertEqual(labels, old)
        json.dumps(result, allow_nan=False)

    def test_inverted_palette_attached_pointer_and_offset(self):
        image, labels, symbols = sample(gap=0, strike=False)
        image = cv.copyMakeBorder(255 - image, 29, 0, 37, 0, cv.BORDER_REPLICATE)

        def offset(box):
            return tuple(value + (37 if i % 2 == 0 else 29) for i, value in enumerate(box))

        labels = [dict(o, box=offset(o["box"])) for o in labels]
        result = observe_clauses(image, labels, [offset(b) for b in symbols])
        (clause,) = result["clauses"]
        self.assertEqual(clause["subject"], offset(symbols[0]))
        self.assertTrue(all(f["stroke"] is None for f in clause["fragments"]))

    def test_pointer_can_point_up(self):
        image, _, boxes = sample()
        h = image.shape[0]
        flipped = [(x, h - b, r, h - y) for x, y, r, b in boxes]
        (clause,) = observe_clauses(cv.flip(image, 0), boxes=flipped)["clauses"]
        self.assertEqual(clause["subject"], flipped[0])
        self.assertIn("ocr", clause["missing"])

    def test_banner_cannot_capture_a_nearby_subject(self):
        image, labels, boxes = sample(arrow=False)
        (clause,) = observe_clauses(image, labels, boxes)["clauses"]
        self.assertEqual(clause["kind"], "banner")
        self.assertIsNone(clause["pointer"])
        self.assertIsNone(clause["subject"])

    def test_reject_ambiguous_and_missing_subjects(self):
        image, labels, boxes = sample()
        (missing,) = observe_clauses(image, labels, boxes[1:])["clauses"]
        self.assertIsNone(missing["subject"])
        self.assertIn("subject", missing["missing"])
        competing = boxes + [(198, 190, 268, 260)]
        result = observe_clauses(image, labels, competing)
        self.assertEqual(result["status"], "ambiguous")
        (clause,) = result["clauses"]
        self.assertIsNone(clause["subject"])
        self.assertTrue(clause["ambiguous"])

    def test_no_ocr_no_invented_text_and_overlapping_labels_are_flagged(self):
        image, labels, boxes = sample()
        (clause,) = observe_clauses(image)["clauses"]
        self.assertIn("ocr", clause["missing"])
        self.assertTrue(all(not p["text"] for p in clause["fragments"]))
        self.assertIsNotNone(clause["subject"])
        labels.append(dict(labels[-1], text="108"))
        self.assertEqual(observe_clauses(image, labels, boxes)["status"], "ambiguous")
        self.assertEqual(observe_clauses(np.zeros_like(image))["status"], "missing")
        with self.assertRaises(ValueError):
            observe_clauses(image, boxes=[(-1, 10, 35, 40)])


if __name__ == "__main__":
    unittest.main()
