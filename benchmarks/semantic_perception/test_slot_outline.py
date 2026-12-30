import numpy as np
import cv2 as cv
import pytest

if __package__:
    from . import slot_selection as select
else:
    import slot_selection as select


def framed(fault=None):
    page = np.full((300, 540, 3), 240, np.uint8)
    members = []
    for i, ink in enumerate(((25, 52, 113), (76, 187, 185), (170, 61, 110))):
        x = 136 + 132 * i
        cv.circle(page, (x, 145), 35, ink, -1, cv.LINE_AA)
        cv.line(page, (x - 3, 110), (x - 3, 119), (212, 213, 210), 5)
        cv.putText(page, chr(69 + i), (x - 21, 162), 0, 1.7, (205, 240, 240), 3, cv.LINE_AA)
        members.append((x - 36, 109, x + 36, 181))
    if fault == "duplicate":
        page[109:181, 232:304] = page[109:181, 100:172]
    after = page.copy()
    x, y = 136, 145
    left = 232 if fault == "wrong" else 100
    radius = 36 if fault == "unchanged" else 42
    x += 6 if fault == "displaced" else 0
    here = np.s_[y - radius:y + radius, x - radius:x + radius]
    after[here] = cv.resize(page[109:181, left:left+72], (2 * radius, 2 * radius))
    if fault == "blank":
        after[here] = 240
    if fault == "content":
        after[132:158, 125:150] = 0
    if fault != "missing":
        cv.rectangle(after, (89, 98), (182, 191), (8, 8, 12), 2)
    if fault == "competitor":
        cv.rectangle(after, (232, 109), (304, 181), (2, 2, 2), 5)
    return page, after, members


def test_selection_can_have_a_separate_padded_border():
    page, image, members = framed()
    b = members[0]
    outline = select._outline(page, image, b)
    assert outline is not None
    l, t, r, d = outline
    patch = cv.resize(image[t:d, l:r], (72, 72))
    delta = cv.absdiff(page[109:181, 100:172], patch).max(axis=2)
    assert (delta[12:-12, 12:-12] > 38).mean() > 0.10
    assert select.observe(page, page, image, members, 0) == outline


@pytest.mark.parametrize("fault", [
    "unchanged", "duplicate", "wrong", "blank", "missing", "displaced", "content", "competitor",
])
def test_an_outer_mark_alone_never_establishes_identity(fault):
    page, image, members = framed(fault)
    assert not select.observe(page, page, image, members, 0)
