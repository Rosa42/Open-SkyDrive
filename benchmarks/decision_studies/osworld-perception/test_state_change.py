from PIL import Image
import pytest

import state_change as s


def event(a="Idle", b="Ready", confidence=.96):
    return {"box": (3, 6, 23, 18), "old": (a, confidence), "new": (b, confidence)}


def test_verify_direction_before_choosing_position():
    assert s.choose([event()], "idle", "READY") == (13, 12)
    assert s.choose([event()], "Ready", "Idle") == "refuse"
    assert s.choose([event(), event("Ready", "Idle")], "Idle", "Ready") == (13, 12)
    assert s.choose([event(), event()], "Idle", "Ready") is None
    assert s.choose([event(), event(confidence=.89)], "Idle", "Ready") is None
    assert s.choose([], "Idle", "Ready") == "refuse"


@pytest.mark.parametrize("bad", ["", " ", "a\n", None, 17])
def test_unreadable_or_low_confidence_is_unknown(bad):
    assert s.choose([event(bad)], "Idle", "Ready") is None


def test_incompatible_images_and_noise_do_not_produce_a_position():
    a = Image.new("RGB", (160, 120))
    b = a.copy()
    b.putpixel((5, 9), (255, 255, 255))
    assert s.observe(a, b, None) is None
    assert s.observe(a, a, None) == []
    assert s.observe(a, a.crop((1, 1, 100, 99)), None) is None
    assert s.observe(a, Image.new("RGB", a.size, "white"), None) is None


def test_ambiguous_regions_cannot_be_selected_by_order():
    assert s.choose([event(), dict(event(), box=(30, 0, 55, 10))], "Idle", "Ready") is None


def test_contrast_does_not_change_the_candidates():
    import state_probe as p
    class Read:
        def recognize(self, crops):
            return [("test", 0.99) for _ in crops]
    for sample in (p.initial(), p.additional(), p.additional(transfer=True)):
        w, _, _ = next(sample)
        base = s.observe(w.old, w.now, Read())
        linear = s.observe(w.old, w.now, Read(), linear=True)
        assert base == linear and base
