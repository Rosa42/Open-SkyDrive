"""Direct observations only. No input device, stored transcript or real image."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import continuous_target as target
    from .caption_proof import CaptionProof, _mark
    from .holding_rows import HoldingRows
else:
    import continuous_target as target
    from caption_proof import CaptionProof, _mark
    from holding_rows import HoldingRows

PLAN = dict(
    gesture="Hold and drag to zoom. Release to return it.",
    targets=["Atlas", "Comet"],
    release=["Clear"],
    avoid=["Persimmon"],
)
MATCH = dict(target=99, label="Atlas", source="speech", evidence="Track Atlas")
FULL = "Hold and drag to zoom · Release to return"
SITE = [306, 145, 526, 211]


def visible(k, seq, text, box, *, motion=False):
    return dict(
        id=k,
        box=box,
        status="tracked",
        velocity=[int(motion), 0],
        evidence=dict(text=dict(seq=seq, ms=seq * 100.0)),
        text=text,
    )


def series(fault="", *, offset=0, shade=False):
    window = HoldingRows()
    plan = dict(PLAN)
    image = np.full((310, 710, 3), 229, np.uint8)

    def ink(text, x, y):
        cv.putText(image, text, (x + offset, y), cv.FONT_HERSHEY_SIMPLEX, 0.7, (19, 18, 17), 2, cv.LINE_AA)

    ink("Hold and drag to zoom", 53, 82)
    cv.circle(image, (309 + offset, 75), 2, (17, 18, 19), -1)
    ink("Release to return", 326, 82)
    if shade:
        image = 255 - image

    def row(i, q, t, x, r, **kw):
        return visible(i, q, t, [x + offset, 57, r + offset, 91], **kw)

    main = FULL
    if fault == "foreign":
        main = "Hold and drag to enlarge · Release to return"
    if fault == "effect":
        plan["gesture"] = "Hold and drag to zoom. Release to close it."
    if fault == "not_guide":
        main = "Please note · Release to return"
    if fault == "target":
        plan["targets"] = ["Atlas", "return"]
    if fault == "override":
        plan["release"] = ["Release to return"]
    if fault == "negation":
        main = "Never hold and drag to zoom · Release to return"
    if fault == "then":
        main = "Hold and drag to zoom · Release to return now"
    if fault == "new_voice":
        plan["gesture"] = "Release to return. Don't hold."
    whole = row(24, 3, main, 49, 525)
    end = row(26, 6, "Release to return", 321, 525, motion=fault == "motion")
    prefix = row(25, 6, "Hold and drag to zoom ·", 49, 334)
    if fault == "cut":
        prefix["text"] += "R"
    if fault == "extra_letter":
        prefix["text"] += "RK"
    if fault == "low_overlap":
        prefix["text"] += "L"
        prefix["box"][2] = 320 + offset
    if fault == "wrong_prefix":
        prefix["text"] = "Hold it."
    if fault == "wrong_end":
        end["text"] = "Release to return now"
    if fault == "separate":
        end["box"][1] += 12
        end["box"][3] += 12
    if fault == "double":
        end["text"] = "Release to return. Release"
    if fault == "not_stationary":
        whole["velocity"] = [1, 0]
    observed = []
    for q in range(1, 9):
        if fault == "jump" and q == 3:
            continue
        state = dict(stream="camera", epoch=1, seq=q, ms=q * 100.0, phase="quiet", reset=None, objects=observed[:])
        if fault == "reset" and q == 3:
            state["reset"] = "time_gap"
        if fault == "other_stream" and q == 3:
            state["stream"] = "fork"
        picture = image.copy()
        if (fault == "changed" and q == 5) or (fault == "blink" and q == 3):
            picture[71, 365 + offset] ^= 1
        if fault == "outside":
            picture[235, 48] = q
        delivery = None
        if q in (2, 4, 7):
            origin = q - 1
            batch = [row(24, origin, main, 49, 525)] if q < 7 else [prefix, end]
            if fault == "single" and q == 2:
                batch = []
            if fault == "missing_pair" and q == 7:
                batch = [end]
            if fault == "stale" and q == 7:
                batch[1]["evidence"]["text"]["seq"] -= 2
            if fault == "live_veto" and q == 7:
                batch.append(row(28, 6, "Cancel", 531, 595))
            sample = SimpleNamespace(stream="camera", epoch=1, seq=origin, ms=origin * 100.0, image=image.copy())
            raw = [dict(text=o["text"], box=list(o["box"])) for o in batch]
            if fault == "redacted" and q == 7:
                raw.append(dict(text="never", box=[319, 54, 345, 88]))
            if fault == "no_receipt" and q == 7:
                batch = []
            if fault == "spoof" and q == 7:
                sample.image[63, 386 + offset] ^= 1
            delivery = (sample, batch, raw)
            if q == 4:
                observed = [whole]
        window.update(state, picture, delivery)
        if q == 5:
            proof = CaptionProof(state, picture, MATCH, 7)
            proof.history = window
        if q > 5:
            proof.observe(state, picture, 8 if fault == "revision" else 7, delivery)
    state["objects"] = [whole, prefix, end]
    if fault == "fresh_hint":
        state["objects"].append(visible(96, 6, "Release", [20, 150, 115, 186]))
    if fault == "conflicting":
        state["objects"].append(visible(97, 6, "Comet", [90, 180, 188, 216]))
    if fault == "detailed_command":
        state["objects"].append(row(31, 6, "instead", 525, 606))
    if fault == "orphan":
        state["objects"].remove(prefix)
    if fault == "old":
        state["ms"] += 1600
    if fault == "same_spot":
        state["objects"].append(dict(end, id=79))
    if fault == "prior_only":
        state["objects"].remove(whole)
    if fault == "new_binding":
        proof.match = dict(MATCH, target=200)
    return target.occluded_request(state, plan, MATCH, SITE, "Track Atlas", caption=proof)


@pytest.mark.parametrize("offset", [0, 65])
@pytest.mark.parametrize("shade", [False, True])
@pytest.mark.parametrize("name", ["", "cut", "outside"])
def test_unchanged_pair_remains_a_control_legend(offset, shade, name):
    assert series(name, offset=offset, shade=shade)


@pytest.mark.parametrize(
    "fault",
    """foreign effect not_guide target override negation then new_voice motion
 extra_letter low_overlap wrong_prefix wrong_end separate double not_stationary jump reset other_stream
 changed blink single missing_pair stale live_veto redacted no_receipt spoof revision fresh_hint
 conflicting detailed_command orphan old same_spot prior_only new_binding""".split(),
)
def test_uncertainty_still_releases(fault):
    assert not series(fault)


def test_antialias_is_not_another_stroke():
    image = np.full((240, 430, 3), 220, np.uint8)
    for text, x in [("Active", 56), ("Info", 215)]:
        cv.putText(image, text, (x, 85), cv.FONT_HERSHEY_SIMPLEX, 1.1, (27, 27, 27), 2, cv.LINE_AA)
    box = (49, 53, 315, 98)
    cv.line(image, (183, 65), (171, 89), (27, 27, 27), 2, cv.LINE_AA)
    marks = _mark(image, box)
    assert marks
    _, left, right, _ = marks
    y = np.flatnonzero(image[:, left, 0] <= 188)[-1]
    image[y, left - 1] = 193
    assert _mark(image, box) == marks
    image[y, left - 3] = 194
    assert not _mark(image, box)


@pytest.mark.parametrize("width", [37, 44, 56, 96])
@pytest.mark.parametrize("side", ["left", "right", "top", "bottom", "stable"])
@pytest.mark.parametrize("channel", [0, 1, 2])
def test_single_channel_one_frame_blink_invalidates_every_intersecting_patch(width, side, channel):
    image = np.full((52, width, 3), 127, np.uint8)
    rect = (15, 10, width - 2, 23)
    x, y, r, b = rect
    region = visible(8, 1, "Hint", list(rect))
    history = HoldingRows()
    for k in range(1, 5):
        current = image.copy()
        if k == 2 and side != "stable":
            i, j = {"left": (x, y + 1), "right": (r - 1, y + 1), "top": (x + 1, y), "bottom": (x + 1, b - 1)}[side]
            current[j, i, channel] ^= 1
        state = dict(seq=k, ms=k * 100.0, stream="test", epoch=5)
        sample = SimpleNamespace(stream="test", epoch=5, seq=1, ms=100.0, image=image)
        history.update(state, current, (sample, [region], [region]) if k == 3 else None)
        current[:] = 0
    assert bool(history.read(state, rect, 1)) == (side == "stable")
