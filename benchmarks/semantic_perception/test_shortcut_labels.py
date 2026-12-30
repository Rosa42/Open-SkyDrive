"""No image reader, model, speech or runtime controller is needed for these cases."""

import copy
import unittest
from types import SimpleNamespace

import cv2 as cv
import numpy as np

if __package__:
    from . import shortcut_labels
    from .shortcut_labels import match_label
else:
    import shortcut_labels
    from shortcut_labels import match_label


def row(text, box, uid=1, *, seq=12, status="observed"):
    return dict(id=uid, text=text, box=box, status=status, evidence={"text": {"seq": seq, "ms": seq * 50}})


def locate(*objects, instructions="Use Launch."):
    return match_label(objects, "launch", "Enter", instructions)


class TestSplitLabelProof(unittest.TestCase):
    """A loose key crop and a tight caption can be two views of a single label."""

    def setUp(self):
        self.instructions = "Press Enter or click Launch immediately when asked."
        self.entries = [dict(key="Enter", visible="Launch", heard="Lee launch")]
        self.picture = np.full((110, 380, 3), 60, np.uint8)
        for text, x in (("Launch", 38), ("Enter", 190)):
            cv.putText(self.picture, text, (x, 62), cv.FONT_HERSHEY_SIMPLEX, 1, (230, 200, 250), 2)
        self.title = dict(row("Launch", [36, 36, 155, 69], 1, seq=2, status="tracked"), since=1)
        self.legend = dict(row("Enter", [142, 30, 286, 75], 2, seq=2), since=2)
        self.merged = dict(row("Launch Enter", [30, 29, 287, 76], 3, seq=6), since=4)
        self.older = dict(row("Enter", [187, 36, 278, 69], 4, seq=1, status="tracked"), since=1)
        self.fragment = dict(row("Launch E", [31, 31, 204, 74], 5, seq=1), since=1)

    def play(self, *, others=(), break_at=None, drop=None, epoch=None, raw_extra=None, ms=None, gap=None):
        proof = shortcut_labels.SplitLabelProof.build(self.entries, self.instructions)
        if proof is None:
            return None
        split = [self.title, self.legend]
        rows = [*split, self.merged, *others]
        for seq in range(1, 10):
            if seq == gap:
                continue
            stamp = ms if seq == 9 and ms is not None else seq * 50
            visible = rows if seq >= 8 else split if seq >= 4 else []
            state = dict(stream="a", epoch=1 if seq != epoch else 2, seq=seq, ms=stamp, phase="quiet", objects=visible)
            if seq in (3, 5, 7):
                sample = SimpleNamespace(stream="a", epoch=1, seq=seq - 1, ms=(seq - 1) * 50, image=self.picture)
                if seq == 3:
                    accepted = split
                else:
                    combined = dict(self.merged, evidence={"text": dict(seq=seq - 1, ms=(seq - 1) * 50)})
                    accepted = [combined]
                raw = accepted + ([raw_extra] if raw_extra and seq == 7 else [])
                proof.submit(sample, [] if drop == seq else accepted, raw)
            image = self.picture.copy()
            if seq == break_at:
                image[44:54, 83:96] = 0
            proof.observe(image, state)
        self.proof = proof
        return match_label(rows, "launch", "Enter", self.instructions, proof=proof)

    def test_requires_two_later_full_receipts_and_an_unbroken_live_crop(self):
        self.assertIsNone(locate(self.title, self.legend, self.merged))
        self.assertIs(self.play(), self.merged)
        self.assertIs(self.play(others=(self.older, self.fragment)), self.merged)
        for failure in (
            dict(drop=3),
            dict(drop=5),
            dict(drop=7),
            dict(break_at=4),
            dict(break_at=9),
            dict(epoch=6),
            dict(gap=8),
            dict(ms=4100),
            dict(raw_extra=row("Cancel", self.title["box"], 16)),
        ):
            with self.subTest(failure=failure):
                self.assertIsNone(self.play(**failure))

    def _split_again(self, fault=""):
        proof = shortcut_labels.SplitLabelProof.build(self.entries, self.instructions)
        for seq in range(1, 9):
            stamp = (seq // 3) * 3
            if seq < 3:
                objects = []
            else:
                full = dict(self.merged, since=1, evidence={"text": dict(seq=1, ms=50)})
                tight = dict(self.older, evidence={"text": dict(seq=2, ms=100)})
                title = dict(self.title, evidence={"text": dict(seq=stamp, ms=stamp * 50)})
                key = dict(self.legend, evidence=title["evidence"])
                if fault == "recent":
                    full["evidence"] = key["evidence"]
                if fault == "old_key":
                    tight["box"] = [102, 36, 248, 69]
                if fault == "changed" and seq >= 5:
                    tight["id"] = 37
                if fault == "duplicate":
                    full["id"] = 1
                if fault == "other":
                    full["text"] = "Launch Enter now"
                if fault == "larger":
                    full["box"] = [3, 3, 347, 105]
                objects = [title, key, full, tight]
                if fault == "conflict":
                    objects.append(row("Cancel", [46, 36, 193, 57], uid=25))
                if fault == "remote":
                    objects.append(row("Launch", [290, 34, 379, 69], uid=26))
                if fault == "no_tight":
                    objects.remove(tight)
                if seq in (3, 6) and not (fault == "single" and seq == 3):
                    packet = SimpleNamespace(stream="s", epoch=1, seq=seq, ms=seq * 50, image=self.picture)
                    raw = [dict(title), dict(key)]
                    if fault == "absent" and seq == 6:
                        raw[1]["box"] = [290, 35, 370, 78]
                    proof.submit(packet, [title, key], raw)
            image = self.picture.copy()
            if fault == "pixel" and seq == 5:
                image[43, 103, 0] ^= 1
            if fault == "gap" and seq == 5:
                continue
            state = dict(stream="s", epoch=1, seq=seq, ms=seq * 50, phase="quiet", objects=objects)
            proof.observe(image, state)
        if fault == "late_rival":
            objects.append(row("Cancel", [35, 44, 127, 68], uid=22))
        return locate(*objects), match_label(objects, "launch", "Enter", self.instructions, proof=proof), title

    def test_split_readings_can_supersede_a_contained_older_join(self):
        for fault in ("", "no_tight"):
            naive, result, title = self._split_again(fault)
            self.assertIsNone(naive)
            self.assertEqual(result, title)

    def test_stale_join_never_outweighs_conflict_or_uncertain_evidence(self):
        for fault in (
            "recent",
            "old_key",
            "changed",
            "duplicate",
            "other",
            "larger",
            "conflict",
            "remote",
            "single",
            "absent",
            "pixel",
            "gap",
            "late_rival",
        ):
            with self.subTest(fault=fault):
                self.assertIsNone(self._split_again(fault)[1])

    def test_next_frame_must_publish_the_split_labels_after_staging(self):
        proof = shortcut_labels.SplitLabelProof.build(self.entries, self.instructions)
        wide = dict(self.merged, since=1, evidence={"text": dict(seq=1, ms=50)})

        def rows(q):
            return [dict(o, evidence={"text": dict(seq=q, ms=q * 50)}) for o in (self.title, self.legend)]

        for seq in range(1, 8):
            q = seq - 1
            obs = [wide, *rows(max(2, q - 1))]
            if seq in (4, 6):
                pair = rows(q)
                proof.submit(SimpleNamespace(stream="x", epoch=1, seq=q, ms=q * 50, image=self.picture), pair, pair)
            if seq == 7:
                obs = [wide, *rows(5)]
            state = dict(stream="x", epoch=1, seq=seq, ms=seq * 50, phase="quiet", objects=obs)
            proof.observe(self.picture, state)
            if seq == 6:
                self.assertIsNone(proof.current)
        self.assertIs(proof.current, obs[1])
        obs[1]["text"] = "Hold"
        self.assertIsNone(proof._resolve(obs))

    def _paired(self, fault=""):
        title = dict(self.title, box=[36, 36, 153, 69])
        key = dict(self.legend, status="tracked", since=1, box=[184, 36, 275, 69])
        old = dict(self.fragment, text="LaunchE", box=[32, 32, 202, 72])
        if fault.startswith("space"):
            old["text"] = "Launch E"
        if fault == "spaces":
            old["text"] = "Launch  E"
        if fault == "space_extra":
            old["text"] = "Launch En"
        if fault == "space_over":
            old["box"][2] = 214
        if fault == "other":
            old["text"] = "LaunchZ"
        if fault == "second_letter":
            old["box"][2] = 214
        if fault == "no_initial":
            old["box"][2] = 190
        if fault == "visual":
            old = dict(old, evidence={**old["evidence"], "visual": {}})
        if fault == "unconfirmed":
            key["since"] = 2
        if fault == "new":
            old["evidence"] = dict(text=dict(seq=2, ms=100))
        if fault == "tracked":
            old["status"] = "tracked"
        if fault == "alias":
            old["id"] = title["id"]
        if fault == "reading":
            old["evidence"] = dict(text=dict(seq=1, ms=110))
        instructions = self.instructions + (" LaunchE is different." if fault == "licensed" else "")
        if fault == "space_licensed":
            instructions += " Launch E is different."
        proof = shortcut_labels.SplitLabelProof.build(self.entries, instructions)
        for seq in range(1, 9):
            if seq == 5 and fault == "space_mutate":
                old = dict(old, text="LaunchE")
            if seq == 5 and fault == "skip":
                continue
            image = self.picture.copy()
            if fault == "pixel" and seq == 5:
                image[43, 103, 0] ^= 1
            rows = [old] if seq < 4 else [old, title, key]
            if fault == "lost_old" and seq == 5:
                rows.remove(old)
            if fault == "rival":
                rows.append(row("Cancel", [45, 35, 135, 65], uid=9))
            if seq in (3, 5, 7):
                sample = SimpleNamespace(stream="s", epoch=1, seq=seq-1, ms=(seq-1)*50, image=self.picture)
                if seq == 3:
                    accepted = [title, key]
                else:
                    newest = dict(self.merged, evidence={"text": dict(seq=seq-1, ms=(seq-1)*50)})
                    accepted = [newest]
                raw = list(accepted)
                if fault == "raw" and seq == 3:
                    raw.append(row("Cancel", [72, 33, 199, 68], uid=9))
                if fault == "foreign_raw" and seq == 3:
                    raw[0] = dict(raw[0], box=[10, 10, 45, 70])
                if fault == "rejected" and seq == 5:
                    accepted = []
                proof.submit(sample, accepted, raw)
            if seq >= 6:
                rows.append(self.merged if seq >= 8 else dict(self.merged, evidence={"text": dict(seq=4, ms=200)}))
            state = dict(stream="s", epoch=1, seq=seq, ms=seq*50, phase="quiet", objects=rows)
            proof.observe(image, state)
            if seq in (6, 7):
                self.assertIsNone(proof.current)
        return match_label(rows, "launch", "Enter", instructions, proof=proof)

    def test_separate_tracked_words_and_later_direct_crops_confirm_only_a_clipped_initial(self):
        self.assertIs(self._paired(), self.merged)
        self.assertIs(self._paired("space"), self.merged)
        for fault in ("spaces", "space_extra", "space_over", "space_licensed", "space_mutate"):
            with self.subTest(fault=fault):
                self.assertIsNone(self._paired(fault))

    def test_separate_words_never_remove_other_conflicts_or_refresh_old_evidence(self):
        for fault in ("other", "second_letter", "no_initial", "visual", "unconfirmed", "new", "tracked",
                      "reading", "alias", "licensed", "skip", "pixel", "raw", "rival", "lost_old",
                      "foreign_raw", "rejected"):
            with self.subTest(fault=fault):
                self.assertIsNone(self._paired(fault))

    def test_other_words_multiple_controls_and_unpaired_key_fragments_remain_conflicts(self):
        for others in (
            (self.fragment,),
            (self.older, dict(self.fragment, text="Launch X")),
            (self.older, dict(self.fragment, box=[32, 31, 243, 74])),
            (dict(self.older, box=[287, 36, 366, 69]),),
            (dict(self.title, id=33, box=[10, 72, 155, 107]),),
            (dict(self.merged, id=33),),
            (dict(self.legend, id=34),),
            (row("Cancel", self.title["box"], 16),),
            (row("Escape", self.legend["box"], 17),),
        ):
            with self.subTest(others=others):
                self.assertIsNone(self.play(others=others))

    def test_explicit_public_pair_and_separate_glyphs_are_required(self):
        original = self.instructions
        for self.instructions in (
            "Press Enter or click Cancel.",
            "Never press Enter or click Launch.",
            "Press Enter or click Launch pad.",
            "Click Launch. Press Enter for something else.",
            "Press Enter or click Launch when Lee does not ask.",
            "Press Enter or click Launch. Press Enter or click Cancel.",
        ):
            self.assertIsNone(self.play())
        self.instructions = original
        original = self.picture.copy()
        for x, right in ((155, 191), (169, 286), (36, 154)):
            self.picture = original.copy()
            self.picture[38:68, x:right] = 200
            self.assertIsNone(self.play())
        self.picture = original
        self.merged["text"] = "Launch-Enter"
        self.assertIsNone(self.play())

    def test_proof_does_not_change_the_spoken_condition_or_survive_a_new_view(self):
        if __package__:
            from .agent import cue_options
        else:
            from agent import cue_options

        self.assertIs(self.play(), self.merged)
        entry = dict(self.entries[0], exclusions=["do not launch", "Iris launch"])
        state = dict(ms=450, objects=[self.title, self.legend, self.merged])
        last = SimpleNamespace(text="Lee launch", final=True, end_ms=410)
        speech = SimpleNamespace(sentences=[last], current=last, ready=True)

        def options():
            return cue_options([entry], state, speech, self.instructions, proof=self.proof)

        self.assertEqual(options(), [(entry, self.merged)])
        for last.text in ("Lee do not launch", "Iris launch", "Lee launch, do not launch"):
            self.assertFalse(options())
        last.text = "Lee launch"
        speech.ready = False
        self.assertFalse(options())
        speech.ready = True
        state["objects"].append(row("Launch", [280, 11, 347, 40], 44))
        self.assertFalse(options())
        state["objects"].pop()
        state["objects"] = copy.deepcopy(state["objects"])
        self.assertFalse(options())


class TestShortcutLabels(unittest.TestCase):
    def test_repeated_combined_label_after_an_overlapping_fragment(self):
        label = dict(row("Launch", [110, 90, 176, 122], 1, seq=7, status="tracked"), since=1)
        legend = dict(row("Enter", [200, 90, 282, 122], 2, seq=5, status="tracked"), since=1)
        combined = dict(row("Launch Enter", [101, 81, 291, 129], 3, seq=12), since=9)
        fragment = row("c Enter", [165, 82, 290, 128], 4, seq=7)
        self.assertIs(locate(label, legend, combined, fragment), combined)
        self.assertIs(locate(legend, label, combined), combined)
        for other in (
            dict(fragment, text="x Enter"),
            dict(fragment, text="Cancel Enter"),
            dict(fragment, status="tracked"),
            dict(fragment, box=[175, 90, 249, 122]),
            dict(fragment, box=[113, 82, 290, 128]),
            row("c Enter", fragment["box"], 4, seq=12),
        ):
            self.assertIsNone(locate(label, legend, combined, other))
        self.assertIsNone(locate(label, legend, dict(combined, since=12), fragment))
        self.assertIsNone(locate(label, dict(legend, since=6), combined, fragment))
        self.assertIsNone(locate(label, legend, combined, fragment, row("Abort", [180, 90, 234, 122], 5)))

    def test_split_words_corroborate_padding_past_single_word_boundaries(self):
        label = row("Launch", [110, 90, 176, 122], 1, seq=4, status="tracked")
        legend = row("Enter", [200, 90, 282, 122], 2, seq=4, status="tracked")
        for dx, dy, needs_legend in ((8, 3, False), (9, 3, True), (8, 4, True), (10, 6, True)):
            merged = row("Launch Enter", [110 - dx, 90 - dy, 282 + dx, 122 + dy], 3, seq=5)
            self.assertEqual(locate(merged, label) is None, needs_legend)
            self.assertIs(locate(merged, label, legend), merged)
            self.assertIs(locate(legend, label, merged), merged)
        previous = row("Launch Enter", [101, 85, 291, 127], 4, seq=3)
        self.assertIs(locate(label, merged, previous, legend), merged)

    def test_split_corroboration_rejects_competing_tracks_misalignment_and_revisions(self):
        label = row("Launch", [110, 90, 176, 122], 1, seq=4, status="tracked")
        legend = row("Enter", [200, 90, 282, 122], 2, seq=4, status="tracked")
        merged = row("Launch Enter", [100, 84, 292, 128], 3, seq=5)
        for alternative in (
            dict(legend, id=1),
            dict(legend, evidence={}),
            dict(legend, evidence={"text": {"seq": 4, "ms": 201}}),
            dict(legend, status="ambiguous"),
            dict(legend, status="visual_return"),
            dict(legend, box=[200, 124, 282, 156]),
            dict(legend, box=[235, 90, 282, 122]),
            dict(legend, box=[200, 90, 239, 122]),
            dict(legend, text="Ente"),
            row("Enter", legend["box"], 2, seq=5),
        ):
            self.assertIsNone(locate(label, merged, alternative))
        for rival in (
            dict(label, id=9, box=[320, 90, 386, 122]),
            dict(merged, id=9, box=[100, 140, 292, 184]),
            dict(legend, id=9),
            row("Launch later", [113, 90, 230, 122], 9, seq=6),
            row("Escape", [200, 90, 282, 122], 9, seq=6),
            row("No", [175, 90, 200, 122], 9, seq=6),
        ):
            self.assertIsNone(locate(label, merged, legend, rival))
        for alternative in (
            dict(merged, status="tracked"),
            dict(merged, status="missing"),
            dict(merged, box=[67, 84, 292, 128]),
            dict(merged, evidence={"text": {"seq": 5, "ms": 150}}),
            dict(merged, evidence={"text": {"seq": 5, "ms": 250}, "visual": {}}),
            row("Launch Enter", merged["box"], 3, seq=3),
        ):
            self.assertIsNone(locate(label, alternative, legend))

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
