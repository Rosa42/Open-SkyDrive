from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .visual_bindings import VisualCycle, cue_state
else:
    from visual_bindings import VisualCycle, cue_state


def frame(x=64, y=40, *, caption="Qx", strength=1, cover=False):
    image = np.full((120, 240, 3), 25, np.uint8)
    patch = image[y : y + 32, x : x + 96]
    patch[:] = (180, 116, 240)
    cv.putText(patch, caption, (16, 23), cv.FONT_HERSHEY_SIMPLEX, 0.7, (20, 20, 20), 2)
    patch[:] = cv.convertScaleAbs(patch, alpha=strength)
    if cover:
        patch[:, :50] = 12
    return image


def object_row(x=64, y=40, *, identity=9, text="Qx", status="tracked", stamp=0):
    return dict(
        id=identity, text=text, box=[x, y, x + 96, y + 32], since=0, status=status, evidence={"text": dict(ms=stamp)}
    )


def state(i, *objects, **kw):
    return {**dict(epoch=1, stream="surface", seq=i, ms=100 * i, phase="changing", objects=list(objects)), **kw}


def begin(**kwargs):
    obj = object_row()
    return VisualCycle(frame(), obj, state(0, obj), **kwargs)


@pytest.mark.parametrize("alteration", [dict(strength=0.24), dict(cover=True)])
def test_first_return_without_new_ocr(alteration):
    cycle = begin()
    cycle.observe(frame(**alteration), state(1))
    assert cycle.away and not cycle.ready
    packet = state(2)
    cycle.observe(frame(), packet)
    assert cycle.ready
    view = cue_state(packet, {"a": cycle})
    (recovered,) = view["objects"]
    assert recovered["id"] == 9 and recovered["text"] == "Qx"
    assert recovered["evidence"] == {"text": {"ms": 0}, "visual": {"seq": 2, "ms": 200}}
    assert packet["objects"] == []
    # Consume once. An identical frame or jitter in OCR IDs cannot create a new edge.
    next_cycle = VisualCycle(frame(), recovered, packet)
    for i in range(3, 9):
        packet = state(i, object_row(identity=100 + i, stamp=100 * i))
        before = deepcopy(packet)
        next_cycle.observe(frame(), packet)
        assert not next_cycle.ready and cue_state(packet, {"a": next_cycle})["objects"] == []
        assert packet == before


def test_jitter_and_different_caption_do_not_rearm():
    cycle = begin()
    for i in range(1, 6):
        im = frame()
        near = cv.imdecode(cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 88])[1], cv.IMREAD_COLOR)
        cycle.observe(near, state(i))
        assert not cycle.ready and not cycle.away
    cycle.observe(frame(strength=0.2), state(6))
    cycle.observe(frame(caption="Fy"), state(7))
    assert not cycle.ready
    cycle.observe(frame(), state(8, object_row(text="Fy")))
    assert not cycle.valid


@pytest.mark.parametrize(
    "reason",
    [
        dict(epoch=2),
        dict(stream="other"),
        dict(reset="time_gap"),
        dict(seq=4),
        dict(ms=500),
        dict(ms=100),
        dict(phase="baseline"),
    ],
)
def test_discontinuity_invalidates_cycle(reason):
    cycle = begin()
    cycle.observe(frame(strength=0.1), state(1))
    packet = state(2, **reason)
    cycle.observe(frame(), packet)
    assert not cycle.ready and not cycle.valid
    assert not cue_state(packet, {"k": cycle})["objects"]


def test_ambiguous_reacquisition_fails_closed():
    cycle = begin()
    cycle.observe(frame(strength=0.1), state(1))
    cycle.observe(frame(), state(2, object_row(status="reappeared")))
    assert not cycle.valid and not cycle.ready


def test_moving_site_uses_current_track_and_preserves_duplicate():
    cycle = begin()
    cycle.observe(frame(x=70, strength=0.3), state(1, object_row(x=70, status="moved", text="")))
    duplicate = object_row(x=142, y=85, identity=18)
    packet = state(2, object_row(x=77, status="moved", text=""), duplicate)
    cycle.observe(frame(x=77), packet)
    assert cycle.ready
    view = cue_state(packet, {"h": cycle})
    assert [o["text"] for o in view["objects"]] == ["Qx", "Qx"]
    assert view["objects"][-1]["box"][0] == 77
    assert cue_state(state(3), {"h": cycle})["objects"] == []


def test_short_cooldown_and_ocr_expiry():
    cycle = begin(ttl_ms=350)
    cycle.observe(frame(strength=0.4), state(1, ms=60))
    cycle.observe(frame(), state(2, ms=120))
    assert not cycle.ready
    cycle.observe(frame(), state(3, ms=230))
    assert cycle.ready
    cycle.observe(frame(), state(4, ms=400))
    assert not cycle.ready and not cycle.valid


def test_whole_scene_fade_does_not_count_as_local_response():
    cycle = begin()
    cycle.observe(cv.add(frame(), (50, 50, 50, 0)), state(1))
    cycle.observe(frame(), state(2))
    assert not cycle.valid and not cycle.ready


def test_one_sided_activity_is_not_a_response_but_surrounding_highlight_is():
    cycle = begin()
    near = frame()
    near[24:40, 48:176] = 215
    cycle.observe(near, state(1))
    cycle.observe(frame(), state(2))
    assert not cycle.ready and not cycle.away
    near[72:88, 48:176] = 215
    cycle.observe(near, state(3))
    cycle.observe(frame(), state(4))
    assert cycle.ready


def test_fresh_ocr_can_extend_a_reference_without_self_refresh():
    cycle = begin(ttl_ms=300)
    cycle.observe(frame(), state(1, object_row(stamp=90)))
    cycle.observe(frame(strength=0.2), state(2))
    cycle.observe(frame(), state(3, ms=350))
    assert cycle.ready and cycle.read_ms == 90
    cycle.observe(frame(), state(4))
    assert not cycle.valid


def test_expired_caption_survives_dim_and_fresh_ocr_permits_one_return():
    # The last press occurred near the end of the previous reading's lifetime.
    obj = object_row()
    cycle = VisualCycle(frame(), obj, state(0, obj, ms=3400))
    for i in (1, 2):
        packet = state(i, object_row(text=""), ms=3400 + i * 150)
        cycle.observe(frame(strength=0.25), packet)
        assert cycle.can_track and cycle.suspended and cycle.away
        assert not cycle.valid and not cycle.ready and cycle.reason == "await_fresh_text"
    packet = state(3, object_row(stamp=3850), ms=3850)
    cycle.observe(frame(), packet)
    assert cycle.valid and cycle.ready and not cycle.suspended and cycle.read_ms == 3850
    (evidence,) = cue_state(packet, {"k": cycle})["objects"]
    assert evidence["status"] == "visual_return"
    consumed = VisualCycle(frame(), evidence, packet)
    for i in range(4, 35):
        packet = state(i, object_row(stamp=3400 + i * 150), ms=3400 + i * 150)
        consumed.observe(frame(), packet)
        assert consumed.valid and not consumed.ready and not consumed.away


def test_expiry_cannot_rearm_without_a_visual_edge():
    cycle = begin(ttl_ms=150)
    cycle.observe(frame(), state(1))
    cycle.observe(frame(), state(2))
    assert cycle.can_track and cycle.suspended
    packet = state(3, object_row(stamp=300))
    cycle.observe(frame(), packet)
    assert cycle.valid and not cycle.away and not cycle.ready
    assert cue_state(packet, {"k": cycle})["objects"] == []


def test_expired_cycle_requires_a_unique_read_after_the_return():
    cycle = begin(ttl_ms=150)
    cycle.observe(frame(strength=0.2), state(1))
    cycle.observe(frame(strength=0.2), state(2))
    for i, obj in enumerate(
        [
            object_row(stamp=200),  # captured while dimmed
            object_row(stamp=230),  # delivered too late
            object_row(stamp=501),  # from the future
            object_row(stamp=600, status="visual_return"),
            object_row(stamp=700, identity=13),
            object_row(stamp=800, identity=13, status="observed"),
        ],
        3,
    ):
        packet = state(i, obj)
        cycle.observe(frame(), packet)
        assert cycle.suspended and not cycle.ready
        assert cue_state(packet, {"k": cycle})["objects"] == []
    packet = state(9, object_row(stamp=900), object_row(x=140, y=85, identity=20, stamp=900))
    cycle.observe(frame(), packet)
    assert cycle.suspended and not cycle.ready
    cycle.observe(frame(), state(10, object_row(stamp=1000)))
    assert cycle.ready


def test_ocr_only_recovery_needs_the_exact_site():
    obj = object_row(status="observed")
    cycle = VisualCycle(frame(), obj, state(0, obj), ttl_ms=150)
    cycle.observe(frame(strength=0.3), state(1))
    cycle.observe(frame(), state(2, object_row(x=65, status="observed", identity=20, stamp=200)))
    assert cycle.suspended and not cycle.ready
    packet = state(3, object_row(status="observed", identity=20, stamp=300))
    cycle.observe(frame(), packet)
    (recovered,) = cue_state(packet, {"k": cycle})["objects"]
    assert recovered["id"] == obj["id"] and recovered["ocr_only"]
    assert VisualCycle(frame(), recovered, packet).ocr_only


@pytest.mark.parametrize("failure", ["source", "caption", "identity", "scene"])
def test_expiration_does_not_weaken_hard_invalidations(failure):
    cycle = begin(ttl_ms=150)
    cycle.observe(frame(strength=0.2), state(1))
    cycle.observe(frame(strength=0.2), state(2))
    assert cycle.suspended
    obj = object_row(stamp=300)
    image, packet = frame(), state(3, obj)
    if failure == "source":
        packet["epoch"] += 1
    if failure == "caption":
        obj["text"] = "Another"
    if failure == "identity":
        obj["status"] = "reappeared"
    if failure == "scene":
        image = cv.add(image, (50, 50, 50, 0))
    cycle.observe(image, packet)
    assert not cycle.can_track and not cycle.suspended and not cycle.ready
    cycle.observe(frame(), state(4, object_row(stamp=400)))
    assert not cycle.can_track and not cycle.valid and not cycle.ready


def test_already_expired_initial_reference_cannot_be_revived():
    obj = object_row(stamp=0)
    cycle = VisualCycle(frame(), obj, state(0, obj, ms=4000))
    assert not cycle.can_track
    cycle.observe(frame(strength=0.2), state(1, ms=4100))
    cycle.observe(frame(), state(2, object_row(stamp=4200), ms=4200))
    assert not cycle.can_track and not cycle.ready


def dim_observation(seq=1, stamp=100, **kwargs):
    item = object_row(stamp=stamp, **kwargs)
    item["evidence"]["text"]["seq"] = seq
    return item


@pytest.mark.parametrize("inset", [0, 2])
def test_independent_dim_read_requires_the_original_site_to_return(inset):
    cycle = begin(ttl_ms=220)
    unread = object_row(text="", status="moved")
    read = dim_observation()
    for track in (unread, read):
        track["box"][2] -= inset
    cycle.observe(frame(strength=0.4), state(1, unread))
    cycle.observe(frame(strength=0.4), state(2, read))
    assert cycle.read_ms == 0 and cycle.away and not cycle.ready
    packet = state(3, object_row(text="", status="moved"))
    cycle.observe(frame(), packet)
    assert cycle.ready and cycle.valid and cycle.read_ms == 100
    (row,) = cue_state(packet, {"k": cycle})["objects"]
    assert row["id"] == read["id"]
    assert row["evidence"] == {"text": {"ms": 100}, "visual": {"seq": 3, "ms": 300}}
    # A held proposal cannot refresh itself from further identical frames.
    cycle.observe(frame(), state(4, object_row(text="")))
    assert cycle.suspended and not cycle.ready


def test_dark_text_is_not_an_action_even_when_old_caption_expires():
    cycle = begin(ttl_ms=220)
    cycle.observe(frame(strength=0.45), state(1, object_row(text="")))
    cycle.observe(frame(strength=0.45), state(2, object_row(text="")))
    packet = state(3, dim_observation(2, 200))
    cycle.observe(frame(strength=0.45), packet)
    assert cycle.suspended and not cycle.ready and cycle.read_ms == 0
    assert not cue_state(packet, {"k": cycle})["objects"]
    cycle.observe(frame(), state(4, object_row(text="")))
    assert cycle.ready and cycle.read_ms == 200


def test_dim_read_is_one_use_and_a_held_return_is_checked_again():
    cycle = begin(ttl_ms=350)
    cleared = object_row(text="")
    cycle.observe(frame(strength=0.4), state(1, cleared))
    cycle.observe(frame(strength=0.4), state(2, cleared))
    cycle.observe(frame(strength=0.4), state(3, dim_observation(2, 200)))
    packet = state(4, cleared)
    cycle.observe(frame(), packet)
    assert cycle.ready and cycle.read_ms == 200
    (evidence,) = cue_state(packet, {"k": cycle})["objects"]
    consumed = VisualCycle(frame(), evidence, packet)
    consumed.observe(frame(), state(5, cleared))
    assert not consumed.away and not consumed.ready
    # In the alternative where delivery was deferred, another visible
    # caption invalidates the provisional reading before it can be used.
    cycle.observe(frame(), state(5, cleared, object_row(x=140, y=85, identity=42)))
    assert cycle.suspended and not cycle.ready


def test_dim_read_rejects_impossible_darkening_even_with_the_same_grayscale_contour():
    cycle = begin(ttl_ms=220)
    tinted = frame()
    site = tinted[40:72, 64:160]
    site[:] = (site * 0.5 + np.array([-10, 28, 0])).astype(np.uint8)
    cycle.observe(tinted, state(1, object_row(text="")))
    cycle.observe(tinted, state(2, dim_observation()))
    cycle.observe(frame(), state(3, object_row(text="")))
    assert not cycle.ready


@pytest.mark.parametrize(
    "read",
    [
        dim_observation(identity=10),
        dim_observation(status="observed"),
        dim_observation(seq=2),
        dim_observation(stamp=101),
        dim_observation(3, 300),
        dim_observation(x=65),
        dim_observation(text="qX"),
        object_row(stamp=100),
        dict(dim_observation(), evidence={"text": {"seq": 1, "ms": 100}, "visual": {"seq": 2, "ms": 200}}),
    ],
)
def test_dim_read_rejects_wrong_source_or_stamp(read):
    cycle = begin(ttl_ms=220)
    cycle.observe(frame(strength=0.4), state(1, object_row(text="")))
    cycle.observe(frame(strength=0.4), state(2, read))
    cycle.observe(frame(), state(3, object_row(text="")))
    assert not cycle.ready and not cycle.valid


@pytest.mark.parametrize(
    "fault",
    [
        "lost_track",
        "duplicate",
        "stale",
        "changed_glyph",
        "invisible",
        "cover",
        "surround",
        "return_shift",
        "return_duplicate",
        "return_lost",
        "return_surround",
        "crossing",
        "two_dim_runs",
    ],
)
def test_dim_read_requires_uninterrupted_unique_evidence(fault):
    cycle = begin(ttl_ms=220)
    dim = frame(strength=0.45)
    first = dim.copy()
    waiting = [object_row(text="")]
    current = [dim_observation()]
    restored = [object_row(text="")]
    bright = frame()
    if fault == "lost_track":
        waiting.clear()
    if fault == "duplicate":
        current.append(object_row(x=140, y=85, identity=20))
    if fault == "changed_glyph":
        first = frame(strength=0.45, caption="Qy")
    if fault == "invisible":
        first = frame(strength=0.01)
    if fault == "cover":
        first = frame(strength=0.45, cover=True)
    if fault == "surround":
        first[30:35, 85:100] = 142
    if fault == "return_shift":
        restored[0]["box"][2] -= 1
    if fault == "return_duplicate":
        restored.append(object_row(x=140, y=85, identity=20))
    if fault == "return_lost":
        restored.clear()
    if fault == "return_surround":
        bright[30:35, 85:100] = 142
    if fault == "crossing":
        current.append(object_row(identity=26, text=""))
    cycle.observe(first, state(1, *waiting))
    cycle.observe(dim, state(2, *current))
    if fault == "two_dim_runs":
        cycle.observe(frame(strength=0.01), state(3, object_row(text=""), ms=240))
        cycle.observe(dim, state(4, object_row(text=""), ms=280))
    packet = state(cycle.seq + 1, *restored, ms=321 if fault == "stale" else 300)
    cycle.observe(bright, packet)
    assert not cycle.ready and not cycle.valid
