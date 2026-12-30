"""Synthetic OCR packets. No model invocation or interaction with a live UI."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.records import analyze_records


def screen():
    im = np.full((450, 770, 3), 24, np.uint8)
    state = dict(width=770, height=450, seq=8, ms=240, epoch=2, stream="v", expires_ms=360, objects=[])
    return im, state


def region(im, state, track, x, y, w, h):
    cv.rectangle(im, (x, y), (x + w - 1, y + h - 1), (82, 108, 145), -1)
    state["objects"].append(dict(id=track, box=[x, y, x + w, y + h], status="tracked", since=2))


def caption(im, state, text, x, y):
    (w, h), _ = cv.getTextSize(text, 0, 0.53, 1)
    l, b = x - w // 2, y + h // 2
    cv.putText(im, text, (l, b), 0, 0.53, (251, 242, 245), 1, cv.LINE_AA)
    ident = 100 + len(state["objects"])
    state["objects"].append(
        dict(
            id=ident,
            text=text,
            status="observed",
            since=4,
            evidence=dict(text=dict(seq=5, ms=150)),
            box=[l - 1, b - h - 1, l + w + 1, b + 3],
        )
    )
    return ident


def rows(vertical=True, n=3, fields=2):
    im, state = screen()
    for i in range(n):
        x, y = (45 + i * 174, 139) if vertical else (231, 33 + i * 96)
        w, h = (138, 172) if vertical else (330, 71)
        region(im, state, 1 + i, x, y, w, h)
        for j in range(fields):
            a, b = (w // 2, round((j + 0.5) * h / fields)) if vertical else (round((j + 0.5) * w / fields), h // 2)
            caption(im, state, chr(65 + j) + str(i), x + a, y + b)
    return im, state


def choices(vertical=False, query=True):
    im, state = screen()
    for i, name in enumerate(("Elm", "Oak", "Pine", "Ash")):
        x, y = (313, 38 + i * 95) if vertical else (72 + i * 158, 176)
        region(im, state, 10 + i, x, y, 132, 73)
        caption(im, state, name, x + 66, y + 37)
    if query:
        caption(im, state, "Delta", 252 if vertical else 375, 217 if vertical else 143)
    return im, state


@pytest.mark.parametrize("vertical,n,fields", [(True, 2, 2), (False, 3, 3), (True, 4, 3), (False, 4, 2)])
def test_order_and_sources_are_frame_local(vertical, n, fields):
    im, state = rows(vertical, n, fields)
    state["objects"].reverse()
    before = deepcopy(state)
    original = im.copy()
    result = analyze_records(im, state)
    assert state == before and np.array_equal(im, original)
    assert result["kind"] == "records" and result["stable"] and result["complete"]
    assert result["axis"] == ("vertical" if vertical else "horizontal")
    assert result["source"] == dict(seq=8, ms=240, epoch=2, stream="v", expires_ms=360)
    assert [(r["key"], r["value"]) for r in result["records"]] == [(f"A{i}", f"B{i}") for i in range(n)]
    for i, row in enumerate(result["records"]):
        assert len(row["fields"]) == fields and row["id"] == 1 + i
        assert row["fields"][0]["sources"][0]["seq"] == 5
    assert result["query"] is None and not result["options"]


def test_missing_value_never_binds_to_a_neighbor():
    im, state = rows()
    state["objects"] = [o for o in state["objects"] if o.get("text") != "B1"]
    r = analyze_records(im, state)
    assert r["kind"] == "records" and r["stable"] and not r["complete"]
    assert [(row["key"], row["value"]) for row in r["records"]] == [("A0", "B0"), ("A2", "B2")]


def test_no_matching_boundaries_or_wrong_viewport():
    im, state = rows()
    assert analyze_records(np.zeros_like(im), state)["kind"] == "unknown"
    state["width"] += 1
    assert analyze_records(im, state)["reason"] == "size_mismatch"


@pytest.mark.parametrize("vertical", [False, True])
def test_query_and_current_control_targets(vertical):
    im, state = choices(vertical)
    r = analyze_records(255 - im, state)
    assert r["kind"] == "options" and r["query"] == "Delta" and r["stable"] and r["complete"]
    assert not r["records"] and not r["ambiguous"]
    assert r["query_field"]["text_ids"] == [108]
    for i, o in enumerate(r["options"]):
        assert o["id"] == i + 10 and o["text_ids"] == [101 + i * 2]
        x, y = o["point"]
        l, t, u, b = state["objects"][2 * i]["box"]
        assert l < x < u and t < y < b
        assert o["text"] == state["objects"][2 * i + 1]["text"]


@pytest.mark.parametrize("change", ["reset", "baseline", "new", "moving", "future", "missing_timing"])
def test_untrusted_evidence_does_not_supply_a_point(change):
    im, state = choices()
    if change == "reset":
        state["reset"] = "gap"
    elif change == "baseline":
        state["phase"] = "baseline"
    elif change == "new":
        state["objects"][-1]["since"] = 8
    elif change == "moving":
        state["objects"][0]["status"] = "moved"
    elif change == "future":
        state["objects"][1]["evidence"]["text"]["seq"] = 12
    else:
        del state["objects"][1]["evidence"]
    r = analyze_records(im, state)
    assert r["kind"] == "options" and not r["stable"]
    assert r["options"][0]["point"] is None


def test_empty_slots_are_explicit_and_untargetable():
    im, state = choices()
    del state["objects"][3]
    r = analyze_records(im, state)
    assert r["kind"] == "options" and not r["complete"] and len(r["options"]) == 4
    assert r["options"][1]["text"] == "" and r["options"][1]["point"] is None
    assert r["options"][2]["text"] == "Pine" and r["options"][2]["id"] == 12


def test_different_ocr_padding_retains_both_sources_for_one_label():
    im, state = choices()
    label = state["objects"][1]
    l, t, r, b = label["box"]
    state["objects"].append(dict(label, id=288, box=[l - 6, t - 4, r + 6, b + 4]))
    observed = analyze_records(im, state)
    assert observed["kind"] == "options" and observed["stable"]
    assert observed["options"][0]["text_ids"] == [101, 288]
    assert observed["options"][0]["text"] == label["text"]


def test_split_line_does_not_create_an_extra_slot():
    im, state = rows()
    original = state["objects"][2]
    x, y, r, b = original["box"]
    caption(im, state, "x", r + 9, (y + b) // 2)
    observed = analyze_records(im, state)
    assert observed["kind"] == "records" and observed["complete"]
    assert observed["records"][0]["value"] == original["text"] + " x"
    assert len(observed["records"][0]["fields"][1]["sources"]) == 2


def test_two_competing_groups_do_not_resolve_by_screen_order():
    im, state = rows(n=2)
    for i in range(2):
        x = 433 + i * 174
        region(im, state, 50 + i, x, 58, 138, 172)
        caption(im, state, f"L{i}", x + 69, 101)
        caption(im, state, f"R{i}", x + 69, 187)
    r = analyze_records(im, state)
    assert r["kind"] == "unknown" and r["ambiguous"] and r["reason"] == "competing_groups"


def test_ambiguous_and_absent_queries():
    im, state = choices(query=False)
    assert analyze_records(im, state)["reason"] == "no_query"
    caption(im, state, "First", 332, 138)
    caption(im, state, "Next", 418, 138)
    r = analyze_records(im, state)
    assert r["kind"] == "unknown" and r["ambiguous"] and not r["options"]


@pytest.mark.parametrize("mode", ["duplicate_key", "duplicate_option", "conflicting_text"])
def test_ambiguous_identity_never_returns_a_target(mode):
    im, state = rows() if mode == "duplicate_key" else choices()
    if mode == "conflicting_text":
        state["objects"].append(dict(state["objects"][1], id=188, text="Other"))
    else:
        state["objects"][4 if mode == "duplicate_key" else 3]["text"] = state["objects"][1]["text"]
    r = analyze_records(im, state)
    assert r["reason"] == mode and r["ambiguous"] and not r["options"] and not r["records"]


def illustrated_choices(side=False, *, ink="•"):
    """A caption and a pictogram per option. OCR also read a detail of one icon."""
    im, state = screen()
    caption(im, state, "Delta", 202 if side else 370, 217 if side else 100)
    for i, name in enumerate(("Soil", "Air", "Cloud")):
        x, y = (265, 47 + i * 114) if side else (117 + i * 181, 146)
        w, h = (196, 95) if side else (150, 130)
        region(im, state, i + 10, x, y, w, h)
        a, b = (x + 48, y + 48) if side else (x + 75, y + 45)
        cv.rectangle(im, (a - 20, b - 22), (a + 20, b + 22), (189, 227, 221), -1)
        cv.line(im, (a - 19, b - 13), (a + 19, b - 13), (45, 117, 127), 2)
        if i == 1:
            cv.circle(im, (a, b + 4), 7, (216, 87, 24), -1)
            spot = [a - 9, b - 5, a + 9, b + 13]
        label = (x + 120, b) if side else (a, y + 98)
        caption(im, state, name, *label)
    state["objects"].append(dict(deepcopy(state["objects"][-1]), id=200, text=ink, box=spot))
    return im, state


@pytest.mark.parametrize("side", [True, False])
def test_one_isolated_icon_detail_can_be_kept_separate_from_option_text(side):
    im, state = illustrated_choices(side)
    state["objects"].reverse()
    before = deepcopy(state)
    result = analyze_records(255 - im if side else im, state)
    assert state == before
    assert result["kind"] == "options" and result["stable"] and result["complete"]
    assert result["query"] == "Delta"
    assert [o["text"] for o in result["options"]] == ["Soil", "Air", "Cloud"]
    owner = result["options"][1]
    assert owner["id"] == 11 and owner["point"] and 200 not in owner["text_ids"]
    assert owner["embedded_mark"]["text_ids"] == [200]
    assert owner["embedded_mark"]["sources"] == [{"id": 200, "seq": 5, "ms": 150}]


@pytest.mark.parametrize("ink", ["+", "2", "x", "↔", ".."])
def test_real_secondary_labels_are_not_filtered_by_position(ink):
    im, state = illustrated_choices(ink=ink)
    r = analyze_records(im, state)
    assert r["kind"] == "unknown" and r["ambiguous"] and not r["options"]


@pytest.mark.parametrize(
    "fault",
    ["outside", "plain", "printed", "no_peer", "conflict", "different_packet", "expired", "future", "reset"],
)
def test_uncertain_icon_detail_still_blocks_the_group(fault):
    im, state = illustrated_choices()
    mark = state["objects"][-1]
    l, t, r, b = mark["box"]
    if fault == "outside":
        mark["box"] = [l + 50, t, r + 50, b]
    elif fault in ("plain", "printed"):
        im[t:b, l:r] = (189, 227, 221)
        if fault == "printed":
            mark["text"] = "?"
            cv.putText(im, "?", (l + 2, b - 2), 0, 0.56, (61, 44, 25), 2)
    elif fault == "no_peer":
        im[160:220, 150:231] = (82, 108, 145)
    elif fault == "conflict":
        state["objects"].append(dict(mark, id=201, text="7"))
    elif fault == "different_packet":
        mark["evidence"]["text"] = dict(seq=4, ms=120)
    elif fault == "expired":
        state["ms"] = 4500
        state["expires_ms"] = 4620
    elif fault == "future":
        mark["evidence"]["text"] = dict(seq=9, ms=270)
    else:
        state["reset"] = "gap"
    result = analyze_records(im, state)
    assert result["kind"] == "unknown" and not result["options"]


def test_a_symbol_used_as_the_only_label_remains_a_real_option():
    im, state = choices()
    state["objects"][1]["text"] = "•"
    result = analyze_records(im, state)
    assert result["kind"] == "options" and result["options"][0]["text"] == "•"


@pytest.mark.parametrize("fault", ["missing_expiry", "expired_state", "partial_caption", "moving_mark", "rival"])
def test_embedded_details_must_not_override_stale_or_competing_sources(fault):
    im, state = illustrated_choices()
    if fault == "missing_expiry":
        state["expires_ms"] = None
    elif fault == "expired_state":
        state["expires_ms"] = state["ms"] - 1
    elif fault == "partial_caption":
        label = state["objects"][2]
        l, t, r, b = label["box"]
        caption(im, state, "A", r + 10, (t + b) // 2)
        state["objects"][-1]["evidence"]["text"] = dict(seq=4, ms=120)
    elif fault == "moving_mark":
        mark = state["objects"][-1]
        state["objects"].append(dict(mark, id=202, evidence=dict(text=dict(seq=4, ms=120))))
        mark["status"] = "moved"
    else:
        # A different pictogram is a second plausible owner of this caption.
        cv.circle(im, (574, 225), 5, (213, 222, 225), -1)
    assert not analyze_records(im, state)["options"]


def pictorial_pairs():
    image, state = screen()
    for i in range(4):
        left = 20 + i * 184
        region(image, state, 10 + i, left, 100, 158, 230)
        cx = left + 79
        for j in range(2):
            y = 134 + 105 * j
            cv.circle(image, (cx, y), 21, (198, 181, 60), -1)
            cv.circle(image, (cx, y), 10, (50, 114, 220), -1)
            caption(image, state, ("Alt" if not j else "Box") + str(i), cx, y + 35)
            state["objects"][-1]["box"][1] -= 2
    state["objects"].append(dict(
        id=60, box=[261, 217, 306, 284], status="tracked", text="Q", since=1,
        velocity=[0, 0], evidence=dict(text=dict(seq=3, ms=100))
    ))
    return image, state


def test_independent_pair_reading_after_stale_mark_spanning_icon_and_caption():
    image, state = pictorial_pairs()
    original = deepcopy(state)
    result = analyze_records(image, state)
    assert result["kind"] == "records"
    assert result["complete"] and result["stable"]
    assert state == original
    assert [(r["key"], r["value"]) for r in result["records"]] == [(f"Alt{i}", f"Box{i}") for i in range(4)]
    assert all(field["sources"][0]["seq"] == 5 for r in result["records"] for field in r["fields"])


@pytest.mark.parametrize("fault", [
    "untracked", "newer", "same", "same_time", "number", "long", "moving", "rows", "stale",
    "gap", "reset", "single", "hollow", "offset", "unpaired", "unsteady", "prefix", "missing",
    "split", "far", "second", "duplicate", "invalid_region", "same_column", "monochrome", "flat",
])
def test_pictorial_pair_never_completes_an_unproven_record(fault):
    image, state = pictorial_pairs()
    mark = state["objects"][-1]
    if fault == "untracked":
        mark["status"] = "observed"
    if fault == "newer":
        mark["evidence"]["text"] = dict(seq=6, ms=190)
    if fault == "same":
        mark["evidence"]["text"] = dict(seq=5, ms=150)
    if fault == "same_time":
        mark["evidence"]["text"] = dict(seq=4, ms=150)
    if fault == "number":
        mark["text"] = "7"
    if fault == "long":
        mark["text"] = "or"
    if fault == "moving":
        mark["velocity"] = [0, 1]
    if fault == "rows":
        mark["text_rows"] = [dict(text="extra")]
    if fault == "stale":
        state.update(ms=1401, expires_ms=1500)
    if fault == "gap":
        state["phase"] = "baseline"
    if fault == "reset":
        state["reset"] = "time_gap"
    if fault == "single":
        image[213:264, 435:496] = (82, 108, 145)
    if fault == "hollow":
        image[213:264, 249:313] = (82, 108, 145)
        cv.line(image, (260, 218), (298, 258), (250, 250, 250), 2)
    if fault in ("monochrome", "flat"):
        cv.circle(image, (283, 239), 21, (240, 240, 240), -1)
        if fault == "monochrome":
            cv.circle(image, (283, 239), 10, (52, 52, 52), -1)
    if fault == "offset":
        mark["box"][0] += 16
    if fault == "unpaired":
        mark["box"][3] = 262
    if fault == "unsteady":
        state["objects"][1]["since"] = state["seq"]
    if fault == "prefix":
        mark["box"][1] -= 40
    if fault == "missing":
        state["objects"].pop(2)
    if fault == "split":
        state["objects"][1]["evidence"]["text"] = dict(seq=6, ms=185)
    if fault == "far":
        mark["box"] = [210, 201, 240, 254]
    if fault == "second":
        state["objects"].append(dict(mark, id=62, box=[444, 216, 491, 280]))
    if fault == "duplicate":
        state["objects"].append(dict(mark, id=62))
    if fault == "invalid_region":
        mark["box"][1] = 84
    if fault == "same_column":
        state["objects"][5]["evidence"]["text"] = dict(seq=6, ms=185)
    result = analyze_records(image, state)
    assert not (result["kind"] == "records" and result["stable"] and result["complete"])
