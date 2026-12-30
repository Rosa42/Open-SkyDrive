"""Synthetic moving sites with delayed recognition, no external assets."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.moving_text import MovingText


def image(x, *, first="XYZ", second="013546279", hue=118):
    img = np.full((160, 400, 3), 40, np.uint8)
    tile = img[40:120, x : x + 160]
    tile[:] = [hue, 180, 215]
    for i, caption in enumerate([first, second]):
        cv.putText(tile, caption, (13, 28 + 32 * i), cv.FONT_HERSHEY_SIMPLEX, 0.6, (5, 5, 5), 2)
    return img


def source(x=10):
    regions = ((20, (x, 40, x + 160, 120)), (30, (x + 4, 76, x + 140, 108)))
    return SimpleNamespace(stream="v", epoch=1, seq=1, ms=50, image=image(x), regions=regions)


def rows(x=10):
    return [
        dict(box=[x + 6, 78, x + 145, 106], text="013546279", confidence=0.93),
        dict(box=[x + 7, 48, x + 80, 74], label="XYZ", confidence=0.95),
    ]


def packet(i=8):
    return dict(stream="v", epoch=1, seq=i, ms=i * 50)


def visible(x=90, *, since=1, status="moved", text=""):
    return {
        20: dict(id=20, box=[x, 40, x + 160, 120], since=since, status=status, text=text, evidence={}),
        30: dict(id=30, box=[x + 4, 76, x + 140, 108], since=since, status=status, text="", evidence={}),
    }


def test_group_follows_current_container_and_retains_ocr_timestamp():
    mm = MovingText()
    assert mm.annotate(source(), rows(), image(90), visible(90), packet()) == 2
    for i in (9, 10, 11):
        x = 90 + 5 * (i - 8)
        current = visible(x)
        assert mm.enrich(image(x), current, packet(i)) == 1
        obj = current[20]
        assert obj["text"] == "XYZ 013546279"
        assert obj["evidence"]["text"] == dict(seq=1, ms=50)
        assert obj["evidence"]["moving_text"] == obj["evidence"]["text"]
        lines = obj["text_rows"]
        assert [line["confidence"] for line in lines] == [0.95, 0.93]
        assert [line["box"][0] for line in lines] == [x + 7, x + 6]
        assert current[30]["text"] == ""


def test_flat_or_invalid_input_does_not_assign_meaning():
    mm = MovingText()
    malformed = [
        dict(box=[-1, 20, 20, 30], text="X"),
        dict(box=[12, 42, 160, 46], text="Y"),
        dict(box=rows()[0]["box"], text="Z", confidence=0.7),
        dict(box=rows()[0]["box"], text="", confidence=1),
    ]
    assert not mm.annotate(source(), malformed, image(90), visible(), packet())
    assert not mm.enrich(image(90), visible(), packet(9))
    with pytest.raises(ValueError):
        MovingText(ttl_ms=float("nan"))


@pytest.mark.parametrize(
    "error", ["lost", "ambiguous", "reappeared", "since", "epoch", "stream", "occluded", "expired", "duplicate"]
)
def test_late_or_ambiguous_text_rejected(error):
    mm = MovingText(ttl_ms=450)
    p = packet()
    current = visible()
    sample = source()
    frame = image(90)
    if error == "lost":
        current.pop(20)
    if error in ("ambiguous", "reappeared"):
        current[20]["status"] = error
    if error == "since":
        current[20]["since"] = 3
    if error == "epoch":
        p["epoch"] = 2
    if error == "stream":
        p["stream"] = "new"
    if error == "occluded":
        frame[:] = 120
    if error == "expired":
        p["ms"] = 600
    if error == "duplicate":
        sample.regions = (*sample.regions, (40, sample.regions[0][1]))
        current[40] = dict(current[20], id=40)
    assert not mm.annotate(sample, rows(), frame, current, p)


def test_lost_track_cannot_resurrect_on_a_later_frame():
    mm = MovingText()
    mm.annotate(source(), rows(), image(90), visible(), packet())
    assert not mm.enrich(image(90), {}, packet(9))
    assert not mm.enrich(image(90), visible(), packet(10))


def test_no_overwrite_of_new_direct_ocr_and_no_stale_slot():
    mm = MovingText()
    mm.annotate(source(), rows(), image(90), visible(), packet())
    current = visible(text="independent")
    assert mm.enrich(image(90), current, packet(9)) == 1
    assert current[20]["text"] == "independent" and "text" not in current[20]["evidence"]
    frame = image(90, second="013546479")
    current = visible()
    assert mm.enrich(frame, current, packet(10)) == 1
    assert current[20]["text"] == "XYZ"
    later = visible()
    mm.enrich(image(90), later, packet(11))
    assert later[20]["text"] == "XYZ"


def test_unchanged_site_stays_unlabelled_until_motion():
    mm = MovingText()
    assert mm.annotate(source(), rows(), image(10), visible(10), packet(1)) == 2
    assert not mm.enrich(image(10), visible(10), packet(2))
    assert mm.enrich(image(14), visible(14), packet(3)) == 1


def test_out_of_order_return_expiry_and_new_source():
    mm = MovingText(ttl_ms=500)
    assert mm.annotate(source(), rows(), image(90), visible(), packet()) == 2
    assert not mm.annotate(source(), rows(), image(90), visible(), packet())
    assert not mm.enrich(image(90), visible(), packet(12))
    assert mm.annotate(source(), rows(), image(90), visible(), dict(packet(), epoch=2)) == 0
