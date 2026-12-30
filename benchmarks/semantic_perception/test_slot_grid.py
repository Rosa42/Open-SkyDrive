"""Labeled office forms and repeated controls drawn in memory."""

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.slot_grid import measure


def form(rows, cols, *, missing=None, occupied=(), headers=True, toolbar=True):
    page = np.full((rows * 67 + 220, cols * 86 + 205, 3), 244, np.uint8)
    for i in range(rows):
        y = 84 + 67 * i
        if headers:
            cv.putText(page, f"R{i}", (39, y + 32), cv.FONT_HERSHEY_SIMPLEX, 0.65, (28, 51, 85), 2)
        for j in range(cols):
            x = 95 + 86 * j
            if i == 0 and headers:
                cv.rectangle(page, (x, 43), (x + 69, 67), (87, 40, 104), -1)
                cv.putText(page, str(j), (x + 28, 62), cv.FONT_HERSHEY_SIMPLEX, 0.6, (222, 204, 199), 1)
            if missing == (i, j):
                continue
            cv.rectangle(page, (x, y), (x + 69, y + 49), (30, 39, 46), 2)
            if (i, j) in occupied:
                cv.circle(page, (x + 35, y + 24), 13, (75, 151, 203), -1)
    if toolbar:
        y = 125 + rows * 67
        for j in range(4):
            x = 95 + j * 52
            cv.circle(page, (x, y), 19, (172, 115, 51), -1)
            cv.putText(page, chr(65 + j), (x - 7, y + 6), cv.FONT_HERSHEY_SIMPLEX, 0.5, (15, 33, 59), 1)
    return page


@pytest.mark.parametrize("turns", range(4))
def test_rotated_form_with_external_labels_and_icons(turns):
    page = form(3, 5, occupied=[(1, 1), (0, 3)])
    image = np.rot90(page, turns).copy()
    seen = measure(image)
    expected = np.zeros((3, 5), bool)
    expected[1, 1] = expected[0, 3] = True
    expected = np.rot90(expected, turns)
    assert seen["status"] == "observed"
    assert seen["shape"] == list(expected.shape)
    assert len(seen["cells"]) == expected.size
    assert seen["member_status"] == "observed" and len(seen["members"]) == 4
    assert seen["header_status"] == {"row": "observed", "col": "observed"}
    for cell in seen["cells"]:
        i, j = cell["row"], cell["col"]
        assert cell["occupancy"] == ("occupied" if expected[i, j] else "empty")
        left, top, right, bottom = cell["box"]
        a, b, c, d = seen["headers"]["row"][i]
        assert top <= (b + d) / 2 <= bottom and (c < left or a > right)
        a, b, c, d = seen["headers"]["col"][j]
        assert left <= (a + c) / 2 <= right and (d < top or b > bottom)


def test_unlabeled_matrix_does_not_invent_headers_or_candidates():
    result = measure(form(2, 2, headers=False, toolbar=False))
    assert result["shape"] == [2, 2]
    assert result["header_status"] == {"row": "unknown", "col": "unknown"}
    assert result["headers"] == {"row": [None, None], "col": [None, None]}
    assert not result["members"] and result["member_status"] == "unknown"


def test_nearby_textured_rectangles_can_be_external_objects():
    page = form(4, 3, toolbar=False)
    for i in range(5):
        x = 108 + 53 * i
        cv.rectangle(page, (x, 369), (x + 37, 409), (40, 91, 131), -1)
        cv.circle(page, (x + 19, 389), 7, (218, 204, 193), -1)
    result = measure(page)
    assert result["member_status"] == "observed" and len(result["members"]) == 5


@pytest.mark.parametrize("location", [(0, 0), (2, 3), (1, 2)])
def test_missing_control_never_filled_in(location):
    result = measure(form(3, 4, missing=location))
    assert result["status"] == "unknown" and not result["cells"]


def test_single_strip_and_blank_page_are_not_a_lattice():
    for frame in (form(1, 7), form(4, 1), np.full((350, 600, 3), 160, np.uint8)):
        result = measure(frame)
        assert result["status"] == "unknown"
        assert not result["cells"] and not result["members"]


def test_duplicate_tables_are_ambiguous():
    panel = form(3, 4, toolbar=False)
    result = measure(np.hstack([panel, panel]))
    assert result["status"] == "ambiguous" and not result["cells"]


def test_competing_labels_do_not_choose_a_side_arbitrarily():
    page = form(3, 4, toolbar=False)
    for j in range(4):
        x = 95 + 86 * j
        cv.rectangle(page, (x, 284), (x + 69, 308), (87, 40, 104), -1)
    result = measure(page)
    assert result["shape"] == [3, 4]
    assert result["header_status"]["col"] == "ambiguous"
    assert result["headers"]["col"] == [None] * 4


def test_multiple_external_groups_abstain_without_losing_cells():
    page = form(4, 4)
    for j in range(3):
        cv.circle(page, (472, 131 + 53 * j), 18, (168, 86, 43), -1)
    result = measure(page)
    assert len(result["cells"]) == 16
    assert result["member_status"] == "ambiguous" and not result["members"]


def test_spots_too_small_for_a_visible_item_leave_occupancy_unknown():
    page = form(3, 3)
    page[112, 132] = 20
    result = measure(page)
    assert result["cells"][0]["occupancy"] == "unknown"
