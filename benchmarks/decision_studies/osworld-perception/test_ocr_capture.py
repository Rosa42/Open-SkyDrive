import math

import pytest
from PIL import Image

import ocr_capture as c


def test_cache_attaches_only_to_source_pixels(tmp_path):
    pixels = Image.new("RGB", (100, 50))
    rows = [dict(text="Option", box=[0, 0, 45, 26], confidence=0.92, task="extra")]
    record = c.record(pixels, rows, 13.4)
    assert set(record) == {"digest", "width", "height", "ms", "lines"}
    assert "task" not in record["lines"][0]
    assert c.load(pixels.copy(), record) == record["lines"]
    for changes in (dict(width=99), dict(ms=-1), dict(digest="other"), dict(lines=None)):
        with pytest.raises(ValueError):
            c.load(pixels, dict(record, **changes))
    pixels.putpixel((3, 5), (0, 10, 0))
    with pytest.raises(ValueError):
        c.load(pixels, record)


@pytest.mark.parametrize("wrong", [
    dict(confidence=math.nan), dict(confidence=-0.01), dict(text=None), dict(box=[3, 4, 1, 5]),
    dict(box=[0, 0, 91, 55]), dict(box=[3, 4, True, 8]), dict(box=[0, -1, 8, 2]),
])
def test_invalid_rows(wrong):
    row = dict(text="ok", confidence=1.0, box=[4, 7, 8, 12])
    with pytest.raises(ValueError):
        c.record(Image.new("RGB", (90, 55)), [dict(row, **wrong)], 12)
