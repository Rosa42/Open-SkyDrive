"""Synthetic evidence only. These tests do not launch models or UI processes."""

from copy import deepcopy
import unittest

if __package__:
    from .visual_proof import reject_reason
else:
    from visual_proof import reject_reason


def region(i, text="", *, label=None, box=None, **fields):
    return dict(id=i, text=text, label=label, box=box, **fields)


def action(text, target=1, op="click", **fields):
    return dict(op=op, description=text, target=target, **fields)


class ProofTests(unittest.TestCase):
    def check(self, candidate, *objects, instructions="Perform the requested edit."):
        return reject_reason(candidate, {"objects": objects}, instructions)

    def test_invented_control_and_same_text_elsewhere(self):
        candidate = action("Click the 'Previous' button")
        self.assertEqual(self.check(candidate, region(1)), "unnamed_target")
        self.assertEqual(self.check(candidate, region(1, "Next"), region(2, "Previous")), "quoted_mismatch")
        self.assertEqual(self.check(candidate, region(1, "Next", label="Previous")), "quoted_mismatch")
        self.assertEqual(self.check(candidate, region(1, "Previous step")), "quoted_mismatch")
        self.assertIsNone(self.check(candidate, region(1, "PREVIOUS")))
        self.assertIsNone(self.check(candidate, region(1, label="Previous")))
        self.assertTrue(self.check(candidate, region(1, "Use the Previous button")))
        self.assertTrue(self.check(candidate, region(1, label="button")))

    def test_caption_and_direct_ocr_revalidated_after_a_change(self):
        candidate = action("Click the Apply button to update the view")
        obj = region(1, "Apply")
        snapshot = deepcopy(obj)
        self.assertIsNone(self.check(candidate, obj))
        self.assertEqual(obj, snapshot)
        obj["text"] = "Cancel"
        self.assertEqual(self.check(candidate, obj), "description_mismatch")
        self.assertTrue(self.check(action("Click Previous to open Cancel"), obj))
        self.assertTrue(self.check(action("Click Apply"), region(1, "ApplyLater")))
        self.assertTrue(self.check(action("Click the Apply button"), region(1, "Click")))
        self.assertTrue(self.check(action("Click the Apply button"), region(1, "the")))
        self.assertTrue(self.check(action("Click the Apply both button"), region(1, "Apply")))
        self.assertTrue(self.check(action("Click item 25"), region(1, "5")))
        self.assertIsNone(self.check(action("Click the ellipse"), region(1, label="ellipse")))
        self.assertTrue(self.check(action("Click ellipse"), region(1, label="rectangle")))

    def test_centered_child_only_and_no_sibling_borrowing(self):
        parent = region(1, box=[2, 2, 120, 76])
        centered = region(2, "Apply", box=[12, 21, 81, 50])
        off_center = region(3, "Decline", box=[15, 56, 81, 68])
        outside = region(4, "Other", box=[1, 1, 121, 79])
        proposal = action("Click the “Apply” button")
        self.assertIsNone(self.check(proposal, parent, centered, off_center, outside))
        self.assertTrue(self.check(action("Click 'Decline'"), parent, centered, off_center))
        self.assertTrue(self.check(action("Click 'Other'"), parent, outside))
        self.assertTrue(self.check(proposal, parent, centered, region(5, "Other", box=centered["box"])))
        self.assertTrue(self.check(proposal, dict(parent, text="Different"), centered))
        centered["status"] = "ambiguous"
        self.assertTrue(self.check(proposal, parent, centered))

    def test_untrusted_session_and_navigation_proposals(self):
        for description in (
            "Click Start once",
            "Open the settings menu",
            "Click the icon to restart",
            "Click Apply to begin again",
            "点击设置",
            "重新开始",
        ):
            self.assertEqual(self.check(action(description), region(1, "Apply")), "session_control")
        self.assertEqual(self.check(action("Click the icon"), region(1, "Restart")), "session_control")
        self.assertTrue(self.check(action("Click Start"), region(1, "Start"), instructions="Click Start once."))

    def test_unresolved_duplicate_or_stale_identity(self):
        candidate = action("Click Apply")
        self.assertEqual(self.check(candidate), "unresolved_target")
        self.assertTrue(self.check(candidate, region(1, "Apply"), region(1, "Apply")))
        self.assertTrue(self.check(candidate, region(1, "Apply", status="reappeared")))
        self.assertTrue(self.check(action("Click Apply", True), region(1, "Apply")))
        self.assertTrue(self.check(action("Click Apply"), region(True, "Apply")))
        self.assertTrue(reject_reason(candidate, {"objects": [region(1, "Apply")], "reset": "gap"}, "edit"))

    def test_typing_validates_destination_and_supplied_payload_independently(self):
        candidate = action("Type 'Ada' in the 'Author' field", op="type", value="Ada")
        instructions = "Set Author to Ada."
        self.assertIsNone(self.check(candidate, region(1, "Author"), instructions=instructions))
        self.assertTrue(self.check(candidate, region(1, "Title"), instructions=instructions))
        self.assertTrue(
            self.check(action("Type 'Ada'", op="type", value="Ada"), region(1, "Ada"), instructions=instructions)
        )
        self.assertTrue(self.check(candidate, region(1, "Author")))

    def test_drag_direction_and_unresolved_waypoints(self):
        regions = [region(1, "Alpha"), region(2, "Beta"), region(3, "Gamma")]
        for description in ("Drag ‘Alpha’ to ‘Gamma’", "Drag Alpha to Gamma"):
            forward = action(description, op="drag", waypoints=[2], destination=3)
            self.assertIsNone(self.check(forward, *regions))
            self.assertTrue(self.check(dict(forward, target=3, destination=1), *regions))
            self.assertTrue(self.check(dict(forward, waypoints=[7]), *regions))
        self.assertTrue(self.check(action("Drag 'Alpha' to 'Beta'", op="drag", destination=3), *regions))

    def test_unicode_symbols_rows_and_safe_abstentions(self):
        self.assertIsNone(self.check(action("点击「确认」按钮"), region(1, "确认")))
        self.assertTrue(self.check(action("点击「确认」按钮"), region(1, "取消")))
        self.assertIsNone(self.check(action("Click '+'"), region(1, "＋")))
        self.assertTrue(self.check(action("Click '+'"), region(1, "-")))
        self.assertIsNone(self.check(action("Click 'Band'"), region(1, text_rows=[{"text": "Band"}])))
        self.assertIsNone(reject_reason({"op": "observe"}, {}, ""))
        self.assertIsNone(reject_reason({"op": "release"}, {}, ""))
        self.assertEqual(reject_reason({"op": "press", "value": "F5"}, {}, ""), "unbound_key")


if __name__ == "__main__":
    unittest.main()
