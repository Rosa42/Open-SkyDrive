import base64
from io import BytesIO
import json

from PIL import Image
import pytest

import owl


def response(obj, reason="stop"):
    text = obj if isinstance(obj, str) else json.dumps(obj)
    return dict(choices=[dict(finish_reason=reason, message=dict(content=text))])


def test_action():
    assert owl.read(response(dict(action="left_click", coordinate=[500, 250])), 1920, 1080) == (960, 270)
    assert owl.read(response(dict(action="refuse", coordinate=[])), 1920, 1080) == "refuse"
    assert owl.read(response(dict(action="abstain", coordinate=[])), 1920, 1080) is None


@pytest.mark.parametrize("obj", [
    dict(action="left_click", coordinate=[1, True]), dict(action="left_click", coordinate=[1, 1000]),
    dict(action="left_click", coordinate=[0, -1]), dict(action="refuse", coordinate=[123, 345]),
    dict(action="left_click", coordinate=[1, 2], command="execute"),
    dict(action="type", coordinate=[1, 2]), dict(action="left_click", coordinate=[12]),
    '{"action":"left_click","action":"refuse","coordinate":[]}', "not valid",
    [{"action":"refuse","coordinate":[]}],
])
def test_invalid_response(obj):
    with pytest.raises(ValueError):
        owl.read(response(obj), 1920, 1080)


def test_truncated_rejected():
    with pytest.raises(ValueError):
        owl.read(response(dict(action="left_click", coordinate=[1, 2]), "length"), 1920, 1080)


def test_payload_has_only_pixels_and_instruction():
    img = Image.new("RGB", (32, 24))
    img.info["id"] = "private path"
    request = owl.payload(img, "Find next")
    assert "private path" not in json.dumps(request)
    media, prompt = request["messages"][-1]["content"]
    assert prompt["text"] == "Find next"
    with Image.open(BytesIO(base64.b64decode(media["image_url"]["url"].split(",")[1]))) as actual:
        assert not actual.info and actual.size == img.size
    assert not request.get("tools")
