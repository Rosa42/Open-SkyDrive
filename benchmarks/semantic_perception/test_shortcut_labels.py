"""No image reader, model, speech or runtime controller is needed for these cases."""

import copy
import unittest

if __package__:
    from .shortcut_labels import match_label
else:
    from shortcut_labels import match_label


def row(text, box, uid=1, *, seq=12, status="observed"):
    return dict(id=uid, text=text, box=box, status=status, evidence={"text": {"seq": seq, "ms": seq * 50}})


def locate(*objects, instructions="Use Launch."):
    return match_label(objects, "launch", "Enter", instructions)


class TestShortcutLabels(unittest.TestCase):
    def test_original_exact_and_qualified_matches(self):
        item = dict(id=1, text="Launch   panel!")
        self.assertIs(locate(item, instructions="Please launch panel."), item)
        self.assertIsNone(locate(item))
        self.assertIsNone(locate(item, dict(item, id=2), instructions="launch panel"))
        self.assertIsNone(locate(dict(text="Launchpad")))
        self.assertIsNone(locate(dict(text="Launc")))
        self.assertIsNone(locate(dict(text="Enter")))
        self.assertIsNone(match_label([dict(text="Enter")], "enter", "Enter", ""))
        self.assertIsNone(match_label([dict(text="Enter")], "", "Enter", ""))

    def test_deduplicate_only_same_site_without_mutation(self):
        first = row("Launch", [20, 10, 80, 30])
        second = row("LAUNCH", [21, 11, 81, 31], 2, seq=11)
        combined = row("Launch Enter", [20, 10, 140, 30], 3, seq=10)
        saved = copy.deepcopy((first, second, combined))
        self.assertIs(locate(first, second, combined), first)
        self.assertIs(locate(combined, second, first), first)
        self.assertEqual((first, second, combined), saved)
        returned = dict(first, status="visual_return")
        self.assertIs(locate(combined, returned), returned)

    def test_disjoint_controls_crossing_tracks_and_nontransitive_overlap(self):
        a = row("Launch", [20, 10, 80, 30])
        for other in (
            row("Launch", [100, 10, 160, 30], 2),
            row("Launch Enter", [90, 10, 211, 30], 2),
            row("Launch Enter", [20, 31, 143, 51], 2),
            row("Launch", [40, 10, 100, 30], 2),
            row("Launch", None, 2),
            row("Launch", [20, 10, 80, 30], 2, status="ambiguous"),
        ):
            self.assertIsNone(locate(a, other))
        self.assertIsNone(locate(dict(a, status="moved"), dict(a, id=2, status="moved")))
        b = row("Launch", [25, 10, 85, 30], 2)
        c = row("Launch", [30, 10, 90, 30], 3)
        self.assertIsNone(locate(a, b, c))
        self.assertIsNone(locate(a, row("Launch panel", [20, 10, 130, 30], 2), instructions="Launch panel."))

    def test_overlap_can_prove_one_duplicated_key_initial(self):
        legend = row("Enter", [90, 11, 140, 31], 2)
        for reading in ("LaunchE", "Launch E"):
            label = row(reading, [20, 10, 100, 30])
            self.assertIs(locate(label, legend), label)
            self.assertIs(locate(legend, label), label)
            self.assertIsNone(locate(label, legend, dict(legend, id=3)))
            self.assertIsNone(locate(label, legend, row("Launch", [170, 10, 220, 30], 4)))
        other = row("FoldS", [20, 10, 70, 30])
        space = row("Space", [60, 10, 110, 30], 2)
        self.assertIs(match_label([other, space], "fold", "Space", "Fold"), other)
        self.assertIsNone(match_label([dict(other, text="Folds"), space], "fold", "Space", "Fold"))

    def test_no_free_prefix_completion_or_guessing(self):
        label = row("LaunchE", [20, 10, 100, 30])
        legend = row("Enter", [90, 10, 140, 30], 2)
        self.assertIsNone(locate(label))
        self.assertIsNone(locate(label, legend, instructions="LaunchE is a distinct label."))
        for reading in ("LauncE", "LauE", "Launche", "LaunchX", "LaunchEn", "LaunchXE", "Launch/e", "Launch?E"):
            self.assertIsNone(locate(dict(label, text=reading), legend))
        for other in (
            dict(legend, text="Ente"),
            dict(legend, text="Enter now"),
            dict(legend, box=[110, 10, 160, 30]),
            dict(legend, box=[99, 10, 149, 30]),
            dict(legend, box=[60, 10, 110, 30]),
            dict(legend, box=[90, 23, 140, 43]),
            dict(legend, box=[90, 10, 90, 30]),
            dict(legend, evidence={}),
            dict(legend, evidence=None),
            dict(legend, id=label["id"]),
            dict(legend, status="visual_return"),
            row("Enter", [90, 10, 140, 30], 2, seq=11),
        ):
            self.assertIsNone(locate(label, other))

    def test_conflicting_caption_blocks_stale_match_even_after_recovery(self):
        clash = row("Cancel", [21, 10, 100, 29], 3, seq=13)
        nearby = row("Cancel", [20, 40, 100, 60], 4)
        old = row("Launch", [20, 10, 100, 30])
        self.assertIsNone(locate(old, clash))
        self.assertIs(locate(old, nearby), old)
        label = dict(old, text="LaunchE")
        legend = row("Enter", [90, 10, 140, 30], 2)
        self.assertIsNone(locate(label, legend, clash))
        self.assertIs(locate(label, legend, nearby), label)


if __name__ == "__main__":
    unittest.main()
