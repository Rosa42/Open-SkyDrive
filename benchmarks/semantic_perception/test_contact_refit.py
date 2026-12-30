"""Synthetic independent control captions and anonymous observation counters."""

from types import SimpleNamespace

import numpy as np
import pytest

if __package__:
    from . import contact_action as contact
else:
    import contact_action as contact


def prepare(count=1):
    im = np.full((105, 86 * (count + 1), 3), 54, np.uint8)
    measurements = []
    for i in range(count + 1):
        offset = 86 * i
        im[46:64, offset + 35 : offset + 48] = 178
        measurements.append(
            {
                "surface": [offset + 12, 14, offset + 73, 71 if i == count else 90],
                "box": [offset + 9, 12, offset + 78, 93],
                "label_boxes": [[offset + 27, 38, offset + 57, 76]],
            }
        )
    return im, measurements


@pytest.mark.parametrize("reverse", [False, True])
@pytest.mark.parametrize("transpose", [False, True])
@pytest.mark.parametrize("invert", [False, True])
def test_only_proven_blank_margin_is_discarded(reverse, transpose, invert):
    im, rows = prepare(0)

    def transform(box):
        x, y, r, b = box
        if reverse:
            y, b = len(im) - b, len(im) - y
        if transpose:
            return [y, x, b, r]
        return [x, y, r, b]

    expected = transform([27, 38, 57, 71])
    region = rows[0]
    region["surface"] = transform(region["surface"])
    region["box"] = transform(region["box"])
    region["label_boxes"] = [transform(region["label_boxes"][0])]
    if reverse:
        im = im[::-1].copy()
    if transpose:
        im = im.transpose(1, 0, 2).copy()
    if invert:
        im = 255 - im
    assert contact._refit(im, region, ()) == expected


@pytest.mark.parametrize(
    "defect", ["cut", "rim", "separate", "faint_edge", "occupied", "conflict", "ambiguous", "outside", "weak", "blank"]
)
def test_incomplete_crops_stay_unknown(defect):
    image, rows = prepare(0)
    region = rows[0]
    occupied = []
    if defect == "cut":
        image[59:74, 41:44] = 178
    if defect == "rim":
        image[59:71, 41:44] = 178
    if defect == "separate":
        image[40:44, 50:53] = 183
    if defect == "faint_edge":
        image[73:75, 39:55] = 63
    if defect == "occupied":
        occupied.append([38, 35, 50, 50])
    if defect == "conflict":
        occupied.append([40, 72, 44, 74])
    if defect == "ambiguous":
        region["label_boxes"].append([15, 19, 23, 27])
    if defect == "outside":
        region["box"][3] = 74
    if defect == "weak":
        image[image > 130] = 57
    if defect == "blank":
        image[:] = 54
    assert contact._refit(image, region, occupied) is None


@pytest.mark.parametrize("ordinary", [0, 1, 3, 4, 5, 8, 31, 32, 33])
def test_existing_crops_have_priority_and_recognition_batch_count_never_grows(monkeypatch, ordinary):
    im, measurements = prepare(ordinary)
    monkeypatch.setattr(contact, "measure", lambda _: measurements)
    calls = []

    def recognize(crops):
        calls.append(len(crops))
        return [("", 0.0)] * len(crops)

    assert contact.reread(im, [], SimpleNamespace(recognize=recognize)) == []
    if ordinary == 0 or ordinary > 32:
        assert not calls
    else:
        assert calls == [2 * (ordinary + int(ordinary % 4 != 0))]


def test_additional_recognition_is_limited_to_one_pair_in_an_existing_batch(monkeypatch):
    image, measurements = prepare(7)
    for region in measurements[-3:]:
        region["surface"][3] = 71
    monkeypatch.setattr(contact, "measure", lambda _: measurements)
    observed = []

    def recognize(crops):
        observed.append(len(crops))
        return [("", 0.0)] * len(crops)

    assert contact.reread(image, [], SimpleNamespace(recognize=recognize)) == []
    assert observed == [12]


@pytest.mark.parametrize("defect", [None, "disagree", "uncertain", "widen", "extra_surface"])
def test_refitted_crop_still_needs_unique_independent_agreement(monkeypatch, defect):
    image, rows = prepare()
    if defect == "widen":
        rows[-1]["label_boxes"][0] = [99, 43, 157, 75]
    if defect == "extra_surface":
        rows.append(dict(rows[-1]))
    monkeypatch.setattr(contact, "measure", lambda _: rows)
    value = str(len(rows))

    def recognize(crops):
        if defect in ("widen", "extra_surface"):
            assert len(crops) == 2
            return [("", 0.0)] * 2
        assert len(crops) == 4
        return [
            ("", 0.0),
            ("", 0.0),
            (value, 0.96),
            ("unknown" if defect == "disagree" else value, 0.81 if defect == "uncertain" else 0.91),
        ]

    seen = contact.reread(image, [], SimpleNamespace(recognize=recognize))
    if defect is None:
        assert len(seen) == 1 and seen[0]["box"] == [113, 38, 143, 71] and seen[0]["confidence"] == 0.91
    else:
        assert seen == []


def instance():
    logs = []
    clause = "Take turns. Press the matching digit when the circle reaches a control."
    obj = contact.Contacts({"selection": "respond", "review": False}, lambda **kw: logs.append(kw), clause)
    obj.counts["no_motion"] = 255
    state = {"epoch": 7, "seq": 37, "ms": 120, "expires_ms": 140, "objects": []}
    return obj, logs, state


def test_aggregates_never_include_observation_payload():
    obj, logs, state = instance()
    state["objects"] = [dict(status="observed", text="Your turn", evidence={"text": {"seq": 37, "ms": 120}})]
    mark = str(len(logs))
    site = dict(id=101, text=mark, source="outline")
    arrival = dict(kind="arrived", text=mark, confidence=0.9, overlap=0.7, target_id=101, track_id=201)
    data = dict(
        reset=False,
        targets=[site],
        events=[
            dict(arrival, kind="approaching"),
            dict(arrival, kind="departed"),
            dict(arrival, confidence=0.1),
            dict(arrival, overlap=0),
            dict(arrival, text="unknown"),
            dict(arrival, text=str(len(site))),
            dict(arrival, target_id=999),
            dict(arrival, track_id=404),
        ],
    )
    obj.sent.add((state["epoch"], 404))
    obj.stream = SimpleNamespace(feed=lambda *_: data)
    assert obj.propose(None, state, lambda: 130) is None
    assert logs[-1] == {
        "event": "contact_counts",
        "counts": {"no_motion": 255, "unconfirmed": 1},
        "checks": {
            "phase_allowed": 1,
            "approaching": 1,
            "departed": 1,
            "arrived": 6,
            "weak": 1,
            "no_overlap": 1,
            "invalid_label": 1,
            "nonunique_label": 1,
            "wrong_target": 1,
            "duplicate": 1,
        },
    }
    assert not obj.checks


@pytest.mark.parametrize("phase", [None, "Wait", "Your turn"])
def test_aggregate_separates_veto_missing_and_unverified_contour(phase):
    obj, logs, state = instance()
    if phase:
        state["objects"] = [dict(status="tracked", text=phase, evidence={"text": {"seq": 37, "ms": 120}})]
    mark = str(len(logs))
    event = dict(kind="arrived", text=mark, confidence=0.9, overlap=0.7, target_id=101, track_id=201)
    data = dict(reset=False, targets=[dict(id=101, text=mark, source="text")], events=[event])
    obj.stream = SimpleNamespace(feed=lambda *_: data)
    assert obj.propose(None, state, lambda: 130) is None
    if phase == "Your turn":
        assert logs[-1]["checks"] == {"phase_allowed": 1, "arrived": 1, "no_outline": 1}
    else:
        assert logs[-1]["checks"] == {"phase_veto" if phase else "phase_unknown": 1, "blocked_arrival": 1}
