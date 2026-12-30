"""Synthetic evidence tests. No model, browser, recordings or task catalogue."""

from copy import deepcopy
import unittest

if __package__:
    from . import continuous_target as targets
else:
    import continuous_target as targets

locate = targets.locate


def item(i, text, status="moved", **more):
    return dict(id=i, text=text, status=status, **more)


def state(*objects, **extra):
    return dict(objects=list(objects), **extra)


class TargetTests(unittest.TestCase):
    def setUp(self):
        self.plan = dict(targets=("Aster", "Birch"), release=(), avoid=())
        self.box = [50, 60, 220, 110]
        self.moving = item(5, "Aster", box=self.box)
        self.match = dict(target=5, label="Aster", evidence="Follow Aster", source="speech")

    def test_status_caption_can_only_corroborate_a_complete_independent_request(self):
        for line in ("Active / Aster", "On air/ Aster", "LIVE／Aster", "in progress / Aster", "Running/Aster"):
            with self.subTest(line=line):
                obj = item(7, line, "observed", box=[10, 3, 210, 28])
                for request in ("Follow Aster", "Trace the Aster"):
                    result = locate(state(obj, self.moving), self.plan["targets"], request)
                    self.assertEqual(result, dict(self.match, evidence=request))
                    self.assertTrue(targets.occluded_request(state(obj), self.plan, result, self.box, request))
                self.assertIsNone(locate(state(obj, self.moving), self.plan["targets"]))
                self.assertIsNone(locate(state(obj, self.moving), self.plan["targets"], "Follow Birch"))
                self.assertTrue(targets.request_veto(line, self.plan["targets"]))
                self.assertFalse(targets.occluded_request(
                    state(obj), self.plan, dict(self.match, source="screen", evidence=line), self.box, ""
                ))

    def test_status_never_excuses_an_instruction_or_an_ambiguous_label(self):
        for line in (
            "Active / Birch", "Aster / Birch", "Active / Aster / Birch", "Active / Aster or Birch",
            "Active / Aster?", "Trace / Aster", "Active / Aster and remove", "Never live / Aster",
            "Wait / Aster", "Aster / Active", "On air / Aster or other", "Ready / Aster",
            "Active / Aster; cancel", "Active / Aster, now", "Stop tracking / Aster",
        ):
            with self.subTest(line=line):
                obj = item(7, line, "observed", box=[10, 3, 210, 28])
                self.assertIsNone(locate(state(obj, self.moving), self.plan["targets"], "Follow Aster"))
                self.assertFalse(targets.occluded_request(state(obj), self.plan, self.match, self.box, "Follow Aster"))
        for status in ("ambiguous", "reappeared"):
            obj = item(7, "Active / Aster", status, box=[10, 3, 210, 28])
            self.assertIsNone(locate(state(obj, self.moving), self.plan["targets"], "Follow Aster"))
            self.assertFalse(targets.occluded_request(state(obj), self.plan, self.match, self.box, "Follow Aster"))

    def test_caption_cannot_ignore_neighboring_text_or_damaged_readings(self):
        obj = item(7, "Active / Aster", "observed", box=[10, 3, 210, 28])
        for suffix in ("not now", "if ready", "or other", "/ other", "But stop", "No"):
            for adjacent in ([212, 3, 296, 27], [8, 3, 42, 26], [32, 24, 105, 46], [10, 29, 210, 50], None):
                peer = item(9, suffix, "observed", box=adjacent)
                self.assertIsNone(locate(state(obj, self.moving, peer), self.plan["targets"], "Follow Aster"))
                self.assertFalse(targets.occluded_request(state(obj, peer), self.plan, self.match, self.box, "Follow Aster"))
        for change in (
            dict(box=None), dict(box=[5, 5, 5, 7]), dict(status="unknown"), dict(text="Active /\nAster"),
            dict(text="Active / Aster\n"), dict(text_rows=[dict(text="if ready")]), dict(box=[8, 12, 7, 10]),
        ):
            suspect = dict(obj, **change)
            self.assertIsNone(locate(state(suspect, self.moving), self.plan["targets"], "Follow Aster"))
            self.assertFalse(targets.occluded_request(state(suspect), self.plan, self.match, self.box, "Follow Aster"))
        for symbol in ("⁄", "∕"):
            invalid = dict(obj, text=f"Active {symbol} Aster")
            self.assertIsNone(locate(state(invalid, self.moving), self.plan["targets"]))
            self.assertTrue(targets.request_veto(f"Trace {symbol} Aster", self.plan["targets"]))

    def test_caption_with_prior_split_needs_same_order_evidence_geometry_and_text(self):
        old = {"text": dict(seq=13, ms=250)}
        new = {"text": dict(seq=15, ms=420)}
        obj = item(7, "Active / Aster", "observed", box=[10, 3, 210, 28], evidence=new)
        first = item(8, "Active", "tracked", box=[12, 4, 80, 27], evidence=old)
        second = item(9, "Aster", "tracked", box=[112, 6, 207, 26], evidence=old)
        voice = "Follow Aster"

        def check(expected, *items):
            self.assertEqual(bool(locate(state(obj, *items, self.moving), self.plan["targets"], voice)), expected)
            self.assertEqual(targets.occluded_request(state(obj, *items), self.plan, self.match, self.box, voice), expected)

        check(True, second, first)
        check(False, first)
        check(False, first, second, dict(first, id=10))
        check(False, dict(first, text="Aster"), dict(second, text="Active"))
        for data in (
            dict(text="Active?"), dict(status="observed"), dict(text_rows=[dict(text="Active")]),
            dict(velocity=[1, 0]), dict(evidence=dict(old, moving_text={})), dict(box=[9, 4, 80, 27]),
            dict(box=[12, 4, 115, 27]), dict(box=[12, 4, 50, 27]), dict(box=[12, 17, 80, 27]),
            dict(box=[28, 4, 80, 27]), dict(evidence=new),
        ):
            check(False, dict(first, **data), second)
        for stamp in ({}, new, {"text": dict(seq=12, ms=420)}, {"text": dict(seq=15, ms=241)},
                      {"text": dict(seq=True, ms=240)}, {"text": dict(seq=14, ms=float("nan"))}):
            check(False, dict(first, evidence=stamp), dict(second, evidence=stamp))

    def test_nonaffirmative_text_never_starts_or_renews_a_hold(self):
        for phrase in (
            "Don't trace Aster", "Do NOT follow Aster", "Don’t trace Aster", "Never choose Aster",
            "Trace everything except Aster", "Trace Aster if ready", "Unless instructed, trace Aster",
            "Trace Aster but wait", "Trace Aster and the replacement", "Trace Aster or the replacement",
            "Trace Birch instead of Aster", "Actually trace Aster", "Wait, I mean Aster",
            "Follow Aster?", "No, Aster", "Release Aster", "Let go of Aster", "Cancel Aster",
            "Trace Aster/Birch", "Follow Aster and Birch", "Aster, then Aster", "Follow Aster, Echo",
            "Trace Echo. Trace Aster", "Try Echo! Trace Aster", "Trace Aster, not the other one",
        ):
            with self.subTest(phrase=phrase):
                self.assertIsNone(locate(state(self.moving), self.plan["targets"], phrase))
                original = dict(self.match, evidence=phrase)
                self.assertFalse(targets.occluded_request(state(), self.plan, original, self.box, phrase))

    def test_fresh_speech_veto_works_even_if_the_plan_has_no_release_label(self):
        for phrase in ("Release", "Let go", "Stop", "Hold off", "Cancel Aster", "Aster or Birch", "not Aster"):
            self.assertTrue(targets.request_veto(phrase, self.plan["targets"]))
        for phrase in ("", "Aster", "Trace the Aster", "Please trace Aster", "Find Aster now"):
            self.assertFalse(targets.request_veto(phrase, self.plan["targets"]))
        self.assertTrue(targets.request_veto("Aster on leave", self.plan["targets"], excluded=["on leave"]))

    def test_static_or_projected_contradiction_survives_occlusion_and_cannot_trigger_a_restart(self):
        for bad in (
            "Do not trace Aster", "Trace Aster if needed", "Follow Aster but only later",
            "Aster or Birch", "Select Birch", "Stop", "Let go", "Please release", "Do not continue.",
        ):
            with self.subTest(bad=bad):
                cue = item(9, bad, "observed", box=[10, 3, 210, 28])
                self.assertIsNone(locate(state(cue, self.moving), self.plan["targets"], "Follow Aster"))
                self.assertIsNone(locate(state(cue, self.moving), self.plan["targets"]))
                self.assertFalse(targets.occluded_request(state(cue), self.plan, self.match, self.box, "Follow Aster"))
                stale = dict(self.match, evidence=bad, source="screen")
                self.assertFalse(targets.occluded_request(state(cue), self.plan, stale, self.box, ""))

    def test_duplicate_ocr_over_the_target_cannot_hide_negation_or_an_exclusion(self):
        plan = dict(self.plan, avoid=("restricted",))
        for line in ("Not Aster", "Aster restricted", "Trace Aster unless ready"):
            with self.subTest(line=line):
                echo = item(4, line, "observed", box=[65, 75, 190, 96])
                self.assertIsNone(locate(state(echo, self.moving), plan["targets"], "Aster", excluded=plan["avoid"]))
                self.assertFalse(targets.occluded_request(state(echo), plan, self.match, self.box, "Follow Aster"))
                projected = dict(self.moving, text_rows=[dict(text=line)], evidence={"moving_text": {}})
                self.assertIsNone(locate(state(projected), plan["targets"], "Aster", excluded=plan["avoid"]))
                self.assertFalse(targets.occluded_request(state(projected), plan, self.match, self.box, "Follow Aster"))

    def test_compound_label_is_one_request_and_other_moving_labels_do_not_veto_it(self):
        plan = dict(self.plan, targets=("Sand and Stone", "Birch"))
        active = dict(self.moving, text="Sand and Stone 24")
        other = item(6, "Birch", box=[230, 60, 350, 110])
        phrase = "Follow the Sand and Stone"
        match = locate(state(active, other), plan["targets"], phrase)
        self.assertEqual(match["target"], 5)
        self.assertTrue(targets.occluded_request(state(other), plan, match, self.box, phrase))

    def test_speech_only_is_grounded_in_approved_full_tokens(self):
        packet = state(item(21, "ALPHA.2\n960"), item(22, "Alpha 20"))
        old = deepcopy(packet)
        for query in ("trace Alpha 2", "trace Ａｌｐｈａ ２"):
            self.assertEqual(
                locate(packet, ["Alpha 2", "Alpha 20"], query),
                dict(target=21, label="Alpha 2", source="speech", evidence=query),
            )
        self.assertEqual(packet, old)
        self.assertIsNone(locate(packet, ["Alpha 2"], "Alpha 20"))
        self.assertIsNone(locate(packet, ["Alpha 2"], "Metalpha 2"))
        self.assertIsNone(locate(packet, ["Alpha 2"], "trace other"))
        self.assertIsNone(locate(packet, [], "trace Alpha 2"))

    def test_static_heading_and_projected_rows_support_semantic_id(self):
        heading = item(3, "Session 5  |  choose Aster now", "observed", box=[30, 2, 200, 30])
        rows = [
            dict(text="Aster", box=[32, 45, 86, 58]),
            dict(text="17", box=[37, 59, 86, 73]),
        ]
        container = item(5, "17", "tracked", text_rows=rows, box=[22, 35, 140, 80], evidence={"moving_text": {}})
        packet = state(heading, container, item(8, "Birch 04"))
        self.assertEqual(
            locate(packet, ["Aster", "Birch"]),
            dict(target=5, label="Aster", source="screen", evidence=heading["text"]),
        )
        self.assertEqual(locate(packet, ["Aster", "Birch"], "Aster")["source"], "speech")
        self.assertIsNone(locate(packet, ["Aster", "Birch"], "Birch"))
        self.assertIsNone(locate(packet, ["Aster", "Birch"], "unrelated"))
        self.assertIsNone(locate(packet, ["Aster", "Birch"], "Aster Birch"))

    def test_separate_unrelated_static_labels_and_motion_from_velocity(self):
        active = item(14, "蓝桥 012", "tracked", velocity=[0.0, -1.0])
        packet = state(item(3, "当前请求切换至蓝桥", "tracked"), item(4, "桃林", "observed"), active)
        result = locate(packet, ["蓝桥", "桃林"])
        self.assertEqual(result, dict(target=14, label="蓝桥", source="screen", evidence="当前请求切换至蓝桥"))
        self.assertIsNone(locate(packet, ["蓝桥", "桃林"], "桃林"))
        active["velocity"] = [0.0, 0.0]
        self.assertIsNone(locate(packet, ["蓝桥", "桃林"]))

    def test_mobile_ocr_echo_is_not_an_independent_request(self):
        dynamic = item(4, "XYZ 7", box=[10, 40, 120, 120])
        duplicate = item(50, "XYZ", "observed", box=[40, 55, 90, 80])
        packet = state(duplicate, dynamic)
        self.assertIsNone(locate(packet, ["XYZ"]))
        self.assertEqual(locate(packet, ["XYZ"], "XYZ")["target"], 4)

    def test_conflicting_request_missing_duplicate_ambiguous_and_reset(self):
        a = item(1, "Aster")
        b = item(2, "Birch")
        request = item(30, "Aster", "observed")
        labels = ["Aster", "Birch"]
        self.assertIsNone(locate(state(a, b, request, item(31, "Birch", "tracked")), labels))
        self.assertIsNone(locate(state(a, b), labels))
        self.assertIsNone(locate(state(b), labels, "Aster"))
        self.assertIsNone(locate(state(a, item(3, "Aster")), labels, "Aster"))
        self.assertIsNone(locate(state(a, item(1, "Birch")), labels, "Aster"))
        self.assertIsNone(locate(state(item(4, "Aster Birch")), labels, "Aster"))
        self.assertIsNone(locate(state(a, reset="time_gap"), labels, "Aster"))
        self.assertIsNone(locate(state(a, phase="baseline"), labels, "Aster"))
        for status in ("ambiguous", "missing", "reappeared", "lost"):
            self.assertIsNone(locate(state(item(1, "Aster", status, velocity=[4, 0])), labels, "Aster"))

    def test_whole_phrase_exclusions_cancel_request_or_prohibit_target(self):
        packet = state(item(9, "Lime"), item(10, "Oak private"))
        options = dict(labels=["Lime", "Oak"], excluded=["pause here", "private"])
        self.assertIsNone(locate(packet, request="Lime pause here", **options))
        self.assertIsNone(locate(packet, request="Oak", **options))
        self.assertEqual(locate(packet, request="Lime", **options)["target"], 9)
        packet["objects"].append(item(5, "Pause here!", "tracked"))
        self.assertIsNone(locate(packet, request="Lime", **options))


if __name__ == "__main__":
    unittest.main()
