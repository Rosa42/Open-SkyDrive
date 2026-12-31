import json

from PIL import Image

from patch_reader import Reader, propose


def test_untrusted_patch_readback_cannot_rewrite_confidence_or_consume_answers():
    calls = []

    def ask(body):
        calls.append(body)
        return dict(choices=[dict(finish_reason="stop", message=dict(content='{"text":"Updated"}'))])

    old, new = (Image.new("RGB", (100, 50), x) for x in ("gray", "white"))
    event = dict(old=("Stale", 0.991), new=("X", 0.82), box=(1, 0, 40, 35))
    frozen = json.dumps(event)
    read = Reader(ask)
    for _ in range(2):
        assert propose(old, new, [event], "Stale", "Updated", read) == (20, 17)
    assert len(calls) == 1 and read.requests == 2
    prompt = calls[0]["messages"][-1]["content"][-1]["text"]
    assert all(part not in prompt for part in ("Stale", "Updated", "X"))
    assert json.dumps(event) == frozen
    assert propose(old, new, [dict(event, new=("X", 0.97))], "Stale", "Updated", read) == "refuse"
    assert len(calls) == 1


def test_bad_reply_is_unknown_and_not_retried():
    reader = Reader(lambda _: dict(choices=[]))
    im = Image.new("RGB", (110, 50))
    for _ in range(2):
        assert reader(im) is None
    assert len(reader.cache) == 1
