"""Synthetic evidence tests. No model, browser, recordings or task catalogue."""

from copy import deepcopy
import unittest

if __package__:
    from .continuous_target import locate
else:
    from continuous_target import locate


def item(i, text, status="moved", **more):
    return dict(id=i, text=text, status=status, **more)


def state(*objects, **extra):
    return dict(objects=list(objects), **extra)


class TargetTests(unittest.TestCase):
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
