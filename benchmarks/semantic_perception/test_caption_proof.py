"""Synthetic captions only. No visual source for an instruction."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import continuous_target as target
    from .caption_proof import CaptionProof
else:
    import continuous_target as target
    from caption_proof import CaptionProof


def view(mark="/", *, reverse=False):
    a = np.full((240, 430, 3), 220, dtype=np.uint8)
    for text, x in (("Active", 56), ("Atlas", 215)):
        cv.putText(a, text, (x, 85), cv.FONT_HERSHEY_SIMPLEX, 1.1, (27, 27, 27), 2, cv.LINE_AA)
    if mark in ("/", "/1", "//", "broken", "speck"):
        cv.line(a, (183, 65), (171, 89), (27, 27, 27), 2, cv.LINE_AA)
    if mark in ("1", "/1"):
        cv.line(a, (193, 65), (193, 89), (27, 27, 27), 2, cv.LINE_AA)
    if mark == "//":
        cv.line(a, (196, 65), (184, 89), (27, 27, 27), 2, cv.LINE_AA)
    if mark == "broken":
        a[74:79, 166:193] = 220
    if mark == "speck":
        a[80:82, 195:197] = 25
    return 255 - a if reverse else a


def scene(seq, **kw):
    return dict(stream="view", epoch=2, ms=80.0 * seq, seq=seq, phase="changing", objects=[], **kw)


def reading(seq, i, text, box):
    return dict(
        id=i,
        text=text,
        box=list(box),
        status="tracked",
        velocity=[0, 0],
        evidence=dict(text=dict(seq=seq, ms=seq * 80.0)),
    )


PLAN = dict(targets=["Atlas", "Compass"], release=["Let go"], avoid=[])
SPOKEN = "Track Atlas"
MATCH = dict(target=20, source="speech", label="Atlas", evidence=SPOKEN)
AREA = [120, 180, 335, 220]
FULL = "Active / Atlas"


def run(case="", *, mark="/", reverse=False, order=False):
    a = view(mark, reverse=reverse)
    proof = CaptionProof(scene(1), a, MATCH, 3)
    first, second = (3, 1) if order else (1, 3)
    main = reading(first, 1, FULL, [49, 53, 315, 98])
    parts = [reading(second, 2, "Active", [51, 55, 160, 95]), reading(second, 3, "Atlas", [208, 54, 311, 95])]
    if case not in ("split", "split_extra", "triple", "same"):
        parts[0].update(text="Active/", box=[51, 55, 215, 95])
    if case in ("split", "split_extra"):
        parts[0].update(text="Active/" + ("1" if case == "split_extra" else ""), box=[51, 55, 215, 95])
    elif case == "triple":
        parts.append(reading(second, 4, "1", [155, 61, 203, 94]))
    elif case == "same":
        parts = [reading(second, 2, "Active/ Atlas", [50, 55, 314, 97])]
    elif case == "new_name":
        parts[1]["text"] = "Compass"
    elif case == "negation":
        parts[0]["text"] = "Not active"
    elif case == "motion":
        parts[0]["velocity"] = [0, 0.3]
    elif case == "reappeared":
        parts[1]["status"] = "reappeared"
    elif case == "distant":
        parts[0]["box"][0] -= 24
    elif case == "cross":
        parts[1]["evidence"]["text"] = dict(seq=2, ms=160.0)
    elif case == "other":
        parts.append(reading(second, 5, "Stop", [320, 55, 361, 95]))
    elif case == "projection":
        parts[1]["evidence"]["moving_text"] = {}
    elif case == "antecedent":
        main["evidence"]["text"] = dict(seq=0, ms=0.0)
    elif case == "single":
        for p in parts:
            p["evidence"]["text"] = dict(seq=first, ms=first * 80.0)
    groups = {first: [main], second: parts}
    for n in range(2, 6):
        state = scene(n)
        img = a.copy()
        if case == "flash" and n == 3:
            img[72:86, 70:90] = 30
        if case == "epoch" and n == 3:
            state["epoch"] += 1
        if case == "stream" and n == 3:
            state["stream"] = "elsewhere"
        if case == "reset" and n == 3:
            state["reset"] = "gap"
        if case == "skip" and n == 3:
            continue
        packet = None
        if n - 1 in groups:
            seq = n - 1
            items = groups[seq]
            sample = SimpleNamespace(seq=seq, ms=80.0 * seq, stream="view", epoch=2, image=a)
            if case == "old_pixels":
                sample.image = a.copy()
                sample.image[55:89, 180:205] = 35
            if case == "wrong_time":
                sample.ms += 11
                for item in groups[seq]:
                    item["evidence"]["text"]["ms"] = sample.ms
            rows = [dict(box=x["box"], text=x["text"]) for x in items]
            if case == "raw_only" and seq == second:
                items = items[:-1]
            if case == "hidden" and seq == second:
                rows.append(dict(text="never", box=[160, 57, 207, 94]))
            packet = sample, items, rows
        proof.observe(state, img, 3 if case != "revision" or n != 3 else 4, packet)
    state["objects"] = [main, *parts]
    if case == "expiry":
        state["ms"] += 2500
    if case == "missing_proof":
        proof = None
    active = dict(MATCH, target=99) if case == "retargeted" else MATCH
    return target.occluded_request(state, PLAN, active, AREA, SPOKEN, caption=proof)


@pytest.mark.parametrize("variant", ["split", "split_extra", "triple", "same"])
@pytest.mark.parametrize("order", [True, False])
@pytest.mark.parametrize("inverse", [True, False])
def test_stable_corroboration_only_for_existing_speech(variant, order, inverse):
    assert run(variant, order=order, reverse=inverse)


@pytest.mark.parametrize("mark", ["//", "/1", "1", "broken", "speck", ""])
def test_separator_must_be_the_only_mark(mark):
    assert not run("split_extra", mark=mark)


@pytest.mark.parametrize(
    "fault",
    [
        "new_name",
        "negation",
        "motion",
        "reappeared",
        "distant",
        "cross",
        "other",
        "projection",
        "antecedent",
        "single",
        "flash",
        "epoch",
        "stream",
        "reset",
        "skip",
        "raw_only",
        "hidden",
        "old_pixels",
        "wrong_time",
        "revision",
        "expiry",
        "missing_proof",
        "retargeted",
    ],
)
def test_never_repairs_ambiguity_or_an_interruption(fault):
    assert not run(fault, order=True)
