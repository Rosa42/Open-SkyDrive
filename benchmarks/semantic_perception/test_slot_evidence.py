"""Fabricated visual fragments, independent of any task's entities or answer key."""

from copy import deepcopy
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import slot_evidence as se
else:
    import slot_evidence as se


def fragment(kind, text="", box=(76, 27, 167, 57), group=0, stroke=None):
    return dict(kind=kind, text=text, box=box, group=group, stroke=stroke)


def clause(*parts, banner=False):
    return dict(
        kind="banner" if banner else "bubble",
        subject=None if banner else (144, 153, 199, 208),
        fragments=list(parts),
    )


TAG = fragment("tag", box=(198, 24, 234, 61), group=1)
BADGE = fragment("symbol", box=(26, 23, 64, 61))
STRIKE = dict(coverage=1, line=[70, 49, 172, 35], scope="fragment")


def test_time_and_tag_reusable_without_mutation():
    src = clause(BADGE, fragment("number", "7:35"), TAG)
    saved = deepcopy(src)
    assert se.parse(src) == dict(kind="request", time="07:35", tag=TAG["box"], subject=src["subject"])
    assert src == saved


def test_do_not_weaken_a_crossed_tag_or_unexplained_icon_to_a_positive_request():
    number = fragment("number", "7:35")
    assert se.parse(clause(number, dict(TAG, stroke=STRIKE))) is None
    image = np.full((96, 250, 3), 220, np.uint8)
    cv.rectangle(image, (32, 30), (58, 54), (43, 36, 38), -1)
    assert se.parse(clause(BADGE, number), image) is None


def test_blocked_times_can_coexist_with_a_positive_time():
    parts = [fragment("number", text, stroke=STRIKE) for text in ("11:05", "14:50")]
    positive = fragment("number", "09:45", box=(205, 28, 284, 56), group=3)
    item = se.parse(clause(*parts, positive))
    assert item["time"] == "09:45" and item["excluded_times"] == ["11:05", "14:50"]
    assert not se.parse(clause(*parts, fragment("number", "11:05")))
    assert not se.parse(clause(positive, fragment("number", "15:50")))


@pytest.mark.parametrize("text", ["24:05", "27:89", "09:60", "11.35", "6:1", "11:20?", "block 11:20"])
def test_reject_invalid_or_unverified_time(text):
    assert not se.parse(clause(fragment("number", text)))


def test_decimal_requires_dial_hands_and_independent_line_crossing_the_separator():
    image = np.full((96, 250, 3), 220, np.uint8)
    cv.circle(image, (45, 42), 17, (43, 36, 38), 2, cv.LINE_AA)
    number = fragment("number", "13.05", stroke=STRIKE)
    src = clause(BADGE, number)
    assert not se.parse(src)
    assert not se.parse(src, image)
    cv.line(image, (45, 42), (45, 33), (12, 39, 31), 2)
    cv.line(image, (45, 42), (52, 45), (12, 39, 31), 2)
    assert se.parse(src, image)["excluded_times"] == ["13:05"]
    assert not se.parse(clause(number), image)
    assert not se.parse(clause(dict(BADGE, group=1), number), image)
    assert not se.parse(clause(BADGE, dict(number, stroke=None)), image)
    low = dict(STRIKE, line=[74, 56, 169, 56])
    assert not se.parse(clause(BADGE, dict(number, stroke=low)), image)


def test_clock_and_time_allow_only_small_ocr_padding_with_independent_dial_evidence():
    image = np.full((96, 250, 3), 220, np.uint8)
    cv.circle(image, (45, 42), 17, (43, 36, 38), 2, cv.LINE_AA)
    for end in [(45, 33), (52, 45)]:
        cv.line(image, (45, 42), end, (12, 39, 31), 2)
    number = fragment("number", "14.20", box=(60, 27, 164, 57), stroke=STRIKE)
    assert se.parse(clause(BADGE, number), image)["excluded_times"] == ["14:20"]
    assert not se.parse(clause(BADGE, dict(number, box=(40, 27, 164, 57))), image)
    assert not se.parse(clause(BADGE, number), np.full_like(image, 220))


def test_line_through_a_circle_is_not_independent_clock_evidence():
    image = np.full((96, 250, 3), 220, np.uint8)
    cv.circle(image, (45, 42), 17, (43, 36, 38), 2, cv.LINE_AA)
    cv.line(image, (24, 42), (179, 42), (12, 39, 31), 2)
    line = dict(STRIKE, line=[24, 42, 179, 42])
    assert not se.parse(clause(BADGE, fragment("number", "13.05", stroke=line)), image)


def _dotted_read(fault=None):
    image = np.full((105, 255, 3), 233, np.uint8)
    cell = (15, 13, 210, 78)
    ink = (23, 18, 16)
    if fault != "no_dial":
        cv.circle(image, (45, 42), 17, ink, 2, cv.LINE_AA)
        for end in ((45, 33), (52, 45)):
            cv.line(image, (45, 42), end, ink, 2)
    for c, x in zip("1625", (78, 101, 149, 172)):
        cv.putText(image, c, (x, 57), 0, 1.05, ink, 2, cv.LINE_AA)
    cv.circle(image, (136, 55), 2, ink, -1)
    if fault != "decimal":
        cv.circle(image, (136, 38), 2, ink, -1)
    if fault not in ("no_line", "stale_line"):
        cv.line(image, (66, 52), (202, 41), (103, 142, 245), 3, cv.LINE_AA)
    rect = (73, 28, 196, 63)
    number = dict(
        fragment("number", "16.25", box=rect, stroke=se.spanning_stroke(image, rect)),
        group_box=cell,
    )
    if fault == "stale_line":
        number["stroke"] = dict(coverage=1.0, line=[66, 52, 202, 41])
    dial = dict(BADGE, group_box=cell)
    parts = [dial, number]
    if fault == "two_dials":
        parts.append(dict(dial))
    packet = dict(clause(*parts), ambiguous=fault == "ambiguous", missing=["ocr"] if fault == "missing" else [])
    proofs = []
    with patch.object(se, "observe_clauses", return_value=dict(status="observed", clauses=[packet])):
        result = se.read(image, [], proofs=proofs)
    return result, proofs


def test_preserve_dotted_ocr_and_verify_two_visible_marks_inside_a_crossed_clock():
    result, proofs = _dotted_read()
    assert result and result[0]["excluded_times"] == ["16:25"]
    assert proofs[0]["raw"] == "16.25" and not proofs[0]["clipped"]
    assert proofs[0]["verified_clock"] == "16:25"
    assert proofs[0]["patch"].shape == (32, 96)


@pytest.mark.parametrize("fault", ["decimal", "no_dial", "two_dials", "no_line", "stale_line", "ambiguous", "missing"])
def test_an_ordinary_decimal_or_incomplete_clock_is_never_a_full_time_witness(fault):
    _, proofs = _dotted_read(fault)
    assert not any(p and p.get("verified_clock") for p in proofs)


def test_compound_exact_order_and_referenced_object():
    other = fragment("symbol", box=(184, 34, 228, 76))
    src = clause(fragment("text", "Exactly 7 interval(s)"), fragment("text", "AFTER", (78, 64, 142, 88)), other)
    assert se.parse(src)["relation"] == dict(op="after", steps=7, other=other["box"])
    assert se.parse(clause(fragment("text", "before"), other))["relation"]["steps"] is None
    assert not se.parse(clause(fragment("text", "before"), dict(other, box=(820, 70, 851, 105))))
    assert not se.parse(clause(fragment("text", "before"), other, BADGE))
    assert not se.parse(clause(fragment("text", "before")))


@pytest.mark.parametrize("text", ["Never before", "at least 8 after", "0 days after", "3 not after", "before or after"])
def test_no_weakened_or_negated_order(text):
    assert not se.parse(clause(fragment("text", text), dict(BADGE, box=(184, 34, 228, 76))))


def test_different_group_clock_icon_is_not_used_as_relation_target():
    other = dict(BADGE, box=(178, 22, 217, 60))
    icon = dict(BADGE, box=(259, 23, 297, 61), group=1)
    title = fragment("number", "13:25", box=(309, 27, 385, 57), group=1)
    packet = se.parse(clause(fragment("text", "After"), other, icon, title))
    assert packet["time"] == "13:25"
    assert packet["relation"]["other"] == other["box"]


def test_ambiguous_partial_or_unrecognized_evidence_abstains():
    src = clause(TAG)
    assert not se.parse(dict(src, ambiguous=True))
    assert not se.parse(dict(src, subject=None))
    assert not se.parse(dict(src, missing=["subject"]))
    assert not se.parse(clause(TAG, TAG))
    assert not se.parse(clause(TAG, fragment("unread")))
    assert not se.parse(clause(fragment("number", "13:44", stroke={"coverage": 0.4})))


def test_banner_needs_observable_predicate():
    title = fragment("number", "05:11")
    closed = clause(TAG, title, fragment("text", "unavailable", box=(255, 20, 359, 58)), banner=True)
    assert se.parse(closed) == dict(kind="closed", subject=None, time="05:11", tag=TAG["box"])
    assert not se.parse(clause(TAG, title, banner=True))
    assert not se.parse(clause(TAG, title, fragment("unread", box=(244, 25, 278, 59)), banner=True))
    verb = fragment("text", "Reassign", box=(5, 24, 74, 58))
    symbol = dict(BADGE, box=(87, 24, 123, 61))
    arrow = fragment("text", "→", box=(137, 31, 171, 54))
    src = clause(verb, symbol, arrow, TAG, banner=True)
    assert se.parse(src) == dict(kind="change", subject=symbol["box"], tag=TAG["box"])
    assert not se.parse(clause(verb, symbol, dict(arrow, text="←"), TAG, banner=True))
    assert not se.parse(clause(symbol, arrow, TAG, banner=True))


def test_unread_revision_can_block_an_old_assignment_but_cannot_create_one():
    image = np.zeros((64, 180, 3), np.uint8)
    for word in ("Reassign", "Unavailable"):
        src = clause(fragment("text", word), banner=True)
        with patch.object(se, "observe_clauses", return_value=dict(clauses=[src])):
            issues = []
            assert not se.read(image, [], issues=issues)
            assert issues == ["unresolved_revision"]


def test_interior_revision_must_identify_its_own_subject_despite_a_spurious_pointer():
    image = np.zeros((95, 320, 3), np.uint8)
    verb = fragment("text", "Reassign", box=(5, 24, 74, 58))
    subject = dict(BADGE, box=(87, 24, 123, 61))
    arrow = fragment("text", "→", box=(137, 31, 171, 54))
    src = dict(clause(verb, subject, arrow, TAG), subject=None, missing=["ocr", "subject"])
    assert se.parse(src, image) == dict(kind="change", subject=subject["box"], tag=TAG["box"])
    assert not se.parse(dict(src, ambiguous=True), image)
    assert not se.parse(dict(src, subject=(270, 5, 309, 55)), image)
    assert not se.parse(dict(src, missing=["unknown"]), image)
    assert not se.parse(dict(src, fragments=[verb, arrow, TAG]), image)
    assert not se.parse(dict(src, fragments=[verb, subject, dict(arrow, text="←"), TAG]), image)


def test_visible_cross_and_arrow_not_a_blank_crop():
    image = np.full((95, 480, 3), 35, np.uint8)
    icon = fragment("unread", box=(255, 25, 291, 61))
    title = fragment("number", "16:45")
    src = clause(title, TAG, icon, banner=True)
    assert not se.parse(src, image)
    cv.line(image, (258, 28), (288, 58), (155, 199, 206), 6)
    cv.line(image, (288, 28), (258, 58), (155, 199, 206), 6)
    assert se.parse(src, image)["kind"] == "closed"
    arrow = fragment("unread", box=(122, 30, 162, 54))
    cv.arrowedLine(image, (123, 42), (159, 42), (240, 143, 121), 4, tipLength=0.36)
    verb = fragment("text", "Move", box=(4, 23, 53, 59))
    symbol = dict(BADGE, box=(66, 23, 104, 61))
    src = clause(verb, symbol, arrow, TAG, banner=True)
    assert se.parse(src, image)["kind"] == "change"
    assert se.parse(src, 255 - image)["kind"] == "change"


def test_read_retains_only_successful_clauses():
    image = np.full((200, 300, 3), 27, np.uint8)
    row = dict(box=(77, 23, 166, 57), text="08:10")
    with patch.object(se, "observe_clauses", return_value=dict(clauses=[clause(TAG), clause()])) as observe:
        assert se.read(image, [row, row]) == [se.parse(clause(TAG))]
        assert len(observe.call_args.args[1]) == 1


@pytest.mark.parametrize(
    "fault",
    ["none", "missing", "change", "closed", "symbol", "unknown", "embedded", "ambiguous", "status", "banner", "two"],
)
def test_only_a_unique_unrevised_bubble_can_supply_a_prospective_subject_hint(fault):
    src = dict(clause(TAG), pointer=(130, 122, 155, 142), missing=[], ambiguous=False)
    if fault == "missing":
        src.update(subject=None, missing=["subject"])
    if fault in ("change", "closed", "symbol", "unknown"):
        value = {"change": "Change", "closed": "Closed", "symbol": "→", "unknown": "Cancel"}
        src["fragments"].insert(0, fragment("text", value[fault]))
    if fault == "embedded":
        src["fragments"].insert(0, fragment("text", "1 change before"))
    if fault == "ambiguous":
        src["ambiguous"] = True
    if fault == "banner":
        src["kind"] = "banner"
    before = deepcopy(src)
    evidence = dict(status="missing" if fault == "status" else "observed", clauses=[src] * (2 if fault == "two" else 1))
    hints = []
    with patch.object(se, "observe_clauses", return_value=evidence):
        assert se.read(None, [], bubble=hints) == se.read(None, [])
    assert hints == ([before] if fault in ("none", "missing") else [])


def _duplicate_pictogram(mark="◆"):
    image = np.full((110, 249, 3), 211, np.uint8)
    image[19:88, 19:104] = (130, 54, 110)
    cv.fillConvexPoly(image, np.array([[60, 31], [82, 53], [60, 75], [38, 53]]), (72, 198, 177))
    group = (14, 14, 110, 94)
    tag = dict(fragment("tag", box=(19, 19, 104, 88)), group_box=group, confidence=0.96)
    nested = dict(fragment("text", mark, (36, 29, 86, 78)), group_box=group)
    number = fragment("number", "16:50", (125, 32, 228, 78), group=1)
    cv.putText(image, number["text"], (128, 63), 0, 0.86, (24, 41, 47), 2)
    return image, clause(tag, nested, number)


@pytest.mark.parametrize("inverted", [True, False])
def test_an_independently_measured_pictogram_retains_the_original_tag(inverted):
    image, src = _duplicate_pictogram()
    before = deepcopy(src)
    result = se.parse(src, 255 - image if inverted else image)
    assert result == dict(kind="request", subject=src["subject"], time="16:50", tag=src["fragments"][0]["box"])
    assert before == src


@pytest.mark.parametrize(
    "mark", ["No", "Move", "Closed", "1", "x", "−", "×", "+", "→", "➜", "✕", "❌", "✚", "🚫", "⛔", "✓", "◀", "◆◆"]
)
def test_nested_text_modifiers_and_operators_are_never_decoration(mark):
    image, src = _duplicate_pictogram(mark)
    assert not se.parse(src, image)


@pytest.mark.parametrize(
    "fault", ["other", "outside", "stroked", "extra", "empty", "thin", "missing", "merged", "ungrouped"]
)
def test_no_deduplication_without_one_contained_illustration(fault):
    image, src = _duplicate_pictogram()
    tag, text, number = src["fragments"]
    if fault == "other":
        text["group"] = 3
    if fault == "outside":
        text["box"] = (10, 30, 87, 80)
    if fault == "stroked":
        text["stroke"] = STRIKE
    if fault == "extra":
        cv.circle(image, (32, 39), 5, (20, 230, 160), -1)
    if fault in ("empty", "thin"):
        image[19:88, 19:104] = (130, 54, 110)
    if fault == "thin":
        cv.line(image, (39, 53), (81, 53), (72, 198, 177), 2)
    if fault == "missing":
        image = None
    if fault == "merged":
        number["group"] = tag["group"]
    if fault == "ungrouped":
        number["group"] = None
    assert not se.parse(src, image)


def _merged_dial(text="● 13.05"):
    image = np.full((96, 250, 3), 225, np.uint8)
    cv.circle(image, (45, 42), 17, (43, 36, 38), 2, cv.LINE_AA)
    for end in ((45, 33), (52, 45)):
        cv.line(image, (45, 42), end, (12, 39, 31), 2)
    cv.putText(image, "13:05", (76, 50), 0, 0.88, (45, 36, 39), 2, cv.LINE_AA)
    cv.line(image, (20, 61), (170, 38), (67, 84, 230), 3, cv.LINE_AA)
    cell = (12, 12, 179, 73)
    raw = dict(fragment("text", text, (24, 21, 169, 63)), group_box=cell)
    raw["stroke"] = dict(se.spanning_stroke(image, raw["box"]), scope="fragment")
    src = dict(clause(raw), box=(5, 5, 190, 90), pointer=(75, 90, 99, 105), missing=[], ambiguous=False)
    ink = dict(fragment("unread"), group_box=cell)
    ink["stroke"] = dict(se.spanning_stroke(image, ink["box"]), scope="fragment")
    split = dict(src, fragments=[dict(BADGE, group_box=cell), ink], missing=["ocr"])
    return image, src, split


@pytest.mark.parametrize("suffix", ["13.05", "13:05"])
def test_a_joint_ocr_box_can_only_recover_the_original_crossed_suffix(suffix):
    image, src, split = _merged_dial("● " + suffix)
    original = deepcopy(src)
    proof = []
    with patch.object(se, "observe_clauses", side_effect=[dict(status="observed", clauses=[c]) for c in (src, split)]):
        records = se.read(image, [], proofs=proof)
    assert records == [dict(kind="request", subject=src["subject"], excluded_times=["13:05"])]
    assert proof[0]["raw"] == suffix and not proof[0]["clipped"]
    assert src == original


@pytest.mark.parametrize(
    "fault",
    [
        "prefix",
        "extra",
        "operator",
        "short",
        "bare",
        "wrong",
        "poster",
        "ambiguous",
        "ink",
        "no_line",
        "gap",
        "clip",
        "group",
        "foreign",
    ],
)
def test_a_joint_ocr_box_cannot_create_a_clock_or_cancellation(fault):
    text = dict(prefix="no 13:05", extra="● 13:05 am", operator="✖ 13:05", short="● 3.05")
    image, src, split = _merged_dial(text.get(fault, "● 13.05"))
    if fault == "bare":
        src["fragments"][0]["stroke"] = None
    if fault == "wrong":
        split["fragments"][0]["group"] = 1
    if fault == "poster":
        split["subject"] = (90, 151, 144, 204)
    if fault == "ambiguous":
        split["ambiguous"] = True
    if fault == "ink":
        split["fragments"].append(fragment("unread", box=(166, 13, 172, 30)))
    if fault == "no_line":
        image[:] = 255
    if fault == "gap":
        split["fragments"][1]["box"] = (90, 26, 222, 63)
    if fault == "clip":
        src["fragments"][0]["box"] = (65, 21, 169, 63)
    if fault == "group":
        src["fragments"][0]["stroke"]["scope"] = "group"
    if fault == "foreign":
        split["fragments"][1]["group_box"] = (72, 14, 170, 73)
    with patch.object(se, "observe_clauses", return_value=dict(status="observed", clauses=[split])):
        assert not se.parse(src, image)


def _framed_clock():
    image = np.full((148, 356, 3), (73, 144, 136), np.uint8)
    image[46:104, 90:241] = (116, 183, 160)
    cv.putText(image, "05:25", (120, 86), 0, 0.94, (17, 36, 31), 2, cv.LINE_AA)
    number = fragment("number", "05:25", (109, 43, 224, 99), group=2)
    number["group_box"] = (87, 42, 244, 108)
    label = fragment("tag", box=(23, 46, 70, 104))
    closed = fragment("text", "Blocked", (250, 54, 331, 90))
    return image, clause(label, number, closed, banner=True)


@pytest.mark.parametrize("inverted", [True, False])
def test_framed_number_needs_independent_closure_and_visibly_matching_margins(inverted):
    image, src = _framed_clock()
    if inverted:
        image = 255 - image
    # Only the expanded crop sees the surrounding horizontal edge.
    border = dict(coverage=1, line=[97, 45, 236, 45])
    with patch.object(se, "spanning_stroke", side_effect=lambda im, b: border if b[1] < 43 else None):
        assert se.parse(src, image) == dict(kind="closed", time="05:25", subject=None, tag=(23, 46, 70, 104))
        assert not se.parse(dict(src, fragments=src["fragments"][:-1]), image)
        assert not se.parse(clause(src["fragments"][1]), image)


@pytest.mark.parametrize("fault", ["other_cell", "no_box", "one_edge", "diagonal", "crossed", "false_rim", "internal"])
def test_a_competing_stroke_or_unsupported_edge_never_supplies_closure(fault):
    image, src = _framed_clock()
    number = src["fragments"][1]
    border = dict(coverage=1, line=[97, 45, 236, 45])
    if fault == "other_cell":
        number["group_box"] = (80, 40, 125, 98)
    elif fault == "no_box":
        number.pop("group_box")
    elif fault == "one_edge":
        image[104:, 90:241] = image[100, 150]
    elif fault == "diagonal":
        border["line"][-1] = 56
    elif fault == "crossed":
        number["stroke"] = dict(coverage=1, line=[97, 61, 236, 84])
    elif fault == "false_rim":
        image[42:50, 90:241] = image[50, 150]
    interior = dict(coverage=1, line=[97, 72, 236, 72]) if fault == "internal" else None
    with patch.object(se, "spanning_stroke", side_effect=lambda im, b: border if b[1] < 43 else interior):
        assert not se.parse(src, image)


def _small_dial(fault=None):
    image, src = _framed_clock()
    label, number, closed = src["fragments"]
    number["box"] = (138, 43, 233, 99)
    image[46:104, 90:241] = image[47, 100]
    ink = (16, 31, 29)
    cv.putText(image, number["text"], (142, 86), 0, 0.85, ink, 2, cv.LINE_AA)
    cx = 103 if fault == "misaligned" else 114
    cv.circle(image, (cx, 72), 14, ink, 2, cv.LINE_AA)
    if fault != "empty":
        cv.line(image, (cx, 64), (cx, 72), ink, 2, cv.LINE_AA)
        cv.line(image, (cx, 72), (cx + 6, 75), ink, 2, cv.LINE_AA)
    dial = fragment("symbol", box=(98, 56, 130, 88), group=number["group"])
    dial["group_box"] = number["group_box"]
    if fault == "other":
        dial["group"] += 1
    elif fault == "no_box":
        dial.pop("group_box")
    elif fault == "moved":
        dial["group_box"] = number["group_box"] = (107, 42, 244, 108)
    elif fault == "decimal":
        number["text"] = "05.25"
    if fault == "request":
        return image, clause(dial, number)
    return image, clause(label, dial, number, closed, banner=True)


def test_independent_closure_can_measure_a_dial_from_its_own_bounds():
    image, src = _small_dial()
    assert se.parse(src, image) == dict(kind="closed", time="05:25", subject=None, tag=(23, 46, 70, 104))


@pytest.mark.parametrize("outline", [_small_dial, _framed_clock])
@pytest.mark.parametrize("incline", [-1, 0, 1])
def test_a_real_connected_stroke_through_glyphs_vetoes_a_stronger_panel_edge(outline, incline):
    image, src = outline()
    assert se.parse(src, image)["kind"] == "closed"
    x, y, r, b = src["fragments"][-2]["box"]
    mid, incline = (y + b) // 2, incline * (b - y) // 3
    cv.line(image, (x - 3, mid + incline), (r + 3, mid - incline), (5, 5, 5), 3, cv.LINE_AA)
    assert not se.parse(src, image)


@pytest.mark.parametrize("fault", ["decimal", "empty", "request", "other", "no_box", "moved", "misaligned"])
def test_dial_rescaling_rejects_competing_or_nonlocal_evidence(fault):
    image, src = _small_dial(fault)
    assert not se.parse(src, image)


def _edge_overlap():
    image = np.full((88, 370, 3), 224, np.uint8)
    cv.rectangle(image, (180, 30), (203, 57), (29, 24, 32), -1)
    cv.circle(image, (227, 44), 17, (69, 91, 176), -1)
    text = fragment("text", "Exactly 2 steps after", (28, 22, 213, 64), group=9)
    other = fragment("symbol", box=(207, 22, 249, 64), group=9)
    text["group_box"] = other["group_box"] = (20, 18, 270, 68)
    return image, clause(text, other)


def test_overlapping_ocr_padding_requires_a_visible_split_inside_the_same_group():
    image, src = _edge_overlap()
    assert se.parse(src, image)["relation"] == dict(op="after", other=src["fragments"][1]["box"], steps=2)
    assert not se.parse(src)
    assert not se.parse(src, np.zeros_like(image))


@pytest.mark.parametrize("fault", ["touch", "other", "wide", "negated", "no_group", "crossed"])
def test_overlapping_fragments_do_not_override_ambiguous_or_negative_evidence(fault):
    image, src = _edge_overlap()
    word, other = src["fragments"]
    if fault == "touch":
        cv.rectangle(image, (190, 40), (215, 46), (31, 52, 88), -1)
    elif fault == "other":
        other["group"] = 3
    elif fault == "wide":
        word["box"] = (28, 22, 231, 64)
    elif fault == "negated":
        word["text"] = "Never after"
    elif fault == "no_group":
        word.pop("group_box")
    else:
        word["stroke"] = STRIKE
    assert not se.parse(src, image)
