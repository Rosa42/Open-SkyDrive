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
