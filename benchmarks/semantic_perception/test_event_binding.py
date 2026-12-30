from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .event_binding import EventBinding, extract, legend, _feedback
else:
    from event_binding import EventBinding, extract, legend, _feedback


def test_explicit_control_and_independent_timing():
    b = [dict(key=k, meaning="Press " + k + " for the indicated motion", heard="") for k in ("L", "Q")]
    assert not extract("Press when it starts", b)
    plan = extract("Watch at “Loading” then tap at “Go ahead”.", b)
    assert plan["trigger"] == "Go ahead" and plan["preparation"] == "Loading"
    controls = dict(groups=[[0, 1]], controls=[dict(box=[20, 60, 45, 90]), dict(box=[45, 60, 75, 90])])
    objects = [
        dict(text="Q", box=[21, 62, 25, 66]),
        dict(text="Down", box=[24, 72, 39, 82]),
        dict(text="L", box=[47, 62, 52, 67]),
        dict(text="Open", box=[53, 72, 73, 82]),
    ]
    actual = legend(controls, objects, plan["allowed"])
    assert actual["open"][0] == "l" and actual["down"][0] == "q"
    assert _feedback(dict(text="Requested · Open", box=[0, 0, 20, 20]), actual) == "open"
    for item in ("Open", "Down · Open", "Open · 500"):
        assert not _feedback(dict(text=item, box=[0, 0, 20, 20]), actual)
    objects[2]["text"] = "Q"
    assert not legend(controls, objects, plan["allowed"])


def _panel(*, vertical=False, labels=(("R", "Index"), ("K", "File"), ("D", "Copy"))):
    frame = np.full((550, 600, 3), (35, 57, 43), np.uint8)
    objects = []
    for i, (key, name) in enumerate(labels):
        x, y = (75, 36 + 150 * i) if vertical else (20 + 180 * i, 343)
        cv.rectangle(frame, (x, y), (x + 139, y + 112), (167, 130, 219), 2)
        for text, left, baseline in [(key, x + 98, y + 30), (name, x + 18, y + 89)]:
            cv.putText(frame, text, (left, baseline), cv.FONT_HERSHEY_SIMPLEX, 0.65, (244, 245, 219), 2)
            w, h = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
            box = [left, baseline - h, left + w, baseline + 3]
            objects.append(dict(id=len(objects) + 1, status="observed", box=box, text=text))
    return frame, objects


def _observer():
    labels = {key.casefold(): f"Respond using {key}" for key in ("K", "D", "R")}
    binding = EventBinding(dict(preparation="Preview", trigger="Proceed", allowed=labels), lambda **kw: None)
    # Isolate the binding, never grant a decision or run a model.
    binding.signals = SimpleNamespace(update=lambda *_: [])
    binding.bank = SimpleNamespace(update=lambda *a, **kw: {})
    return binding


def _state(objects, seq=0):
    return dict(objects=objects, seq=seq, ms=seq * 90, epoch=0)


@pytest.mark.parametrize("vertical", [False, True])
def test_two_line_controls_use_independent_geometry_and_fresh_ocr(vertical):
    image, objects = _panel(vertical=vertical)
    binding = _observer()
    assert not binding.observe(image, _state([]))
    assert not binding.legend
    assert not binding.observe(image, _state(objects, 1))
    assert {k: v[0] for k, v in binding.legend.items()} == {"index": "r", "file": "k", "copy": "d"}
    # Both markers move to other siblings. A cached layout must not cache their associations.
    changed, rows = _panel(vertical=vertical, labels=(("D", "Index"), ("K", "File"), ("R", "Copy")))
    assert not binding.observe(changed, _state(rows, 2))
    assert binding.legend["copy"][0] == "r"
    assert binding.legend["index"][0] == "d"


def test_projected_rows_and_parent_are_not_competing_captions():
    image, objects = _panel()
    parent = dict(id=19, text="R Index", text_rows=objects[:2], box=[21, 344, 157, 453])
    binding = _observer()
    binding.observe(image, _state([parent, *objects[2:]]))
    assert binding.legend["index"][0] == "r"


def test_cached_geometry_cannot_rescue_conflicting_unread_or_stale_badge():
    image, objects = _panel()
    binding = _observer()
    event = dict(id=11, event="continued", anchor=[21, 60, 71, 88], phase="trigger")
    binding.signals.update = lambda *_: [event]
    binding.bank.update = lambda *a, **kw: {11: {"label": "index"}}
    assert binding.observe(image, _state(objects))[0]["key"] == "r"
    for seq, rows in enumerate(
        (
            objects[1:],
            [dict(objects[0], confidence=0.3), *objects[1:]],
            [dict(objects[0], status="ambiguous"), *objects[1:]],
            [dict(objects[0], status="lost"), *objects[1:]],
            [dict(objects[0], text="M"), *objects[1:]],
            [dict(objects[0], box=objects[1]["box"]), *objects[1:]],
            [*objects, dict(objects[0], text="D")],
            [*objects, dict(objects[1], text="Archive")],
        ),
        1,
    ):
        assert not binding.observe(image, _state(rows, seq))
        assert "index" not in binding.legend


def test_duplicate_label_and_unrelated_text_outside_controls():
    image, rows = _panel(labels=(("R", "Edit"), ("K", "Edit"), ("D", "View")))
    rows.append(dict(id=66, text="K", box=[60, 30, 76, 62]))
    binding = _observer()
    binding.observe(image, _state(rows))
    assert set(binding.legend) == {"view"}
    empty = np.full_like(image, 144)
    binding.observe(empty, {**_state(rows, 1), "reset": True})
    assert not binding.legend


def _timeline():
    image, controls = _panel()
    binding = _observer()
    taught = []

    def teach(ident, label):
        taught.append((ident, label))
        return True

    binding.bank.teach = teach

    def feed(seq, *, ended=(), reports=(), reset=False, issued=()):
        binding.issued.update(issued)
        events = [dict(id=k, phase="trigger", event="disappeared", reason="missing") for k in ended]
        binding.signals.update = lambda *_: events
        rows = list(controls)
        for label, sample, ms in reports:
            evidence = {} if sample is None else dict(text=dict(seq=sample, ms=ms))
            rows.append(dict(text="Result · " + label, box=[14, 38, 121, 66], evidence=evidence))
        binding.observe(image, dict(_state(rows, seq), reset=reset))

    return feed, taught


def test_delayed_report_captured_before_end_cannot_label_the_next_event():
    feed, taught = _timeline()
    # The earlier report first becomes readable on a later disappearance.
    feed(9, ended=[44], reports=[("File", 5, 450)])
    assert not taught
    feed(13, reports=[("Copy", 11, 990)])
    assert taught == [(44, "copy")]


def test_report_before_disappearance_is_not_buffered_for_a_future_event():
    feed, taught = _timeline()
    feed(7, reports=[("File", 6, 540)])
    feed(8, ended=[28])
    assert not taught


def test_capture_time_can_disambiguate_two_ended_events_at_delivery():
    feed, taught = _timeline()
    feed(5, ended=[19])
    feed(9, ended=[28], reports=[("Index", 6, 540)])
    feed(13, reports=[("Copy", 9, 810)])
    assert taught == [(19, "index"), (28, "copy")]


def test_two_eligible_events_stay_ambiguous_when_one_expires_in_transit():
    feed, taught = _timeline()
    feed(1, ended=[19])
    feed(10, ended=[28])
    feed(20, reports=[("Index", 11, 990)])
    assert not taught


@pytest.mark.parametrize("source,ms", [(None, None), (5, 720), (7, 360), (11, 990), (7, 1200)])
def test_missing_inconsistent_and_future_report_evidence_is_not_training_data(source, ms):
    feed, taught = _timeline()
    feed(6, ended=[44])
    feed(10, reports=[("Index", source, ms)])
    assert not taught


def test_simultaneous_ends_expiry_and_reset_do_not_authorize_a_label():
    feed, taught = _timeline()
    feed(7, ended=[55, 56])
    feed(9, reports=[("File", 7, 630)])
    feed(30, ended=[72])
    feed(32, reset=True, reports=[("Copy", 31, 2790)])
    feed(35, ended=[81])
    feed(55, reports=[("File", 36, 3240)])
    assert not taught


def test_issued_event_still_competes_for_a_delayed_report():
    feed, taught = _timeline()
    feed(3, ended=[21])
    feed(6, ended=[22], issued=[22])
    feed(8, reports=[("Index", 7, 630)])
    assert not taught


def test_a_persistent_status_cannot_label_more_than_one_example():
    feed, taught = _timeline()
    feed(8, ended=[28])
    feed(10, reports=[("File", 8, 720)])
    feed(11, ended=[31], reports=[("File", 8, 720)])
    feed(14, reports=[("File", 12, 1080)])
    assert taught == [(28, "file")]


def test_motion_context_requires_a_complete_fresh_group_on_both_sides_of_reset():
    image, objects = _panel()
    binding = _observer()
    seen = []
    binding.bank.update = lambda *a, **kw: seen.append(kw) or {}

    def feed(seq, stamp, rows=objects, reset=None, surface=image):
        lines = [dict(o, evidence=dict(text=dict(seq=stamp, ms=stamp * 90))) for o in rows]
        state = dict(_state(lines, seq), stream="test", epoch=1 if seq < 5 else 2, reset=reset)
        binding.observe(surface, state)
        return seen[-1]

    feed(1, 1)
    first = feed(3, 2)
    assert first["stream"] == "test" and first["legend"]
    assert not feed(4, 3, rows=objects[1:])["legend"]
    binding.issued.add(18)
    result = feed(5, 3, reset="time_gap")
    assert not result["legend"] and result["reset"] == "time_gap" and not binding.issued
    assert not feed(6, 7)["legend"]
    assert feed(7, 5)["legend"] == first["legend"]
    # Control identities and positions are both significant, independent of iteration order.
    assert feed(8, 7, rows=objects[::-1])["legend"] == first["legend"]
    different, rows = _panel(labels=(("D", "Index"), ("K", "File"), ("R", "Copy")))
    assert feed(9, 8, rows=rows, surface=different)["legend"] != first["legend"]
    missing = [dict(o, evidence=dict(text=dict(seq=10))) for o in objects]
    binding.observe(image, dict(_state(missing, 10), stream="test", epoch=2))
    assert not seen[-1]["legend"]


@pytest.mark.parametrize("shift", [0, 6])
def test_recovered_examples_still_need_a_new_motion_and_remeasured_sites(shift):
    image, objects = _panel()
    log = []
    binding = EventBinding(
        dict(preparation="Preview", trigger="Proceed", allowed={c: c for c in "rkd"}),
        lambda **row: log.append(row),
    )

    def frame(seq, *, motion=None, end=False, reset=None, visible=True):
        offset = shift if seq >= 9 else 0
        view = np.roll(image, offset, axis=1)
        events = []
        ms = 60 * seq + (250 if seq >= 8 else 0)
        stamp = dict(text=dict(seq=seq, ms=ms))
        rows = [
            dict(o, box=[v + offset if i % 2 == 0 else v for i, v in enumerate(o["box"])], evidence=stamp)
            for o in objects if visible
        ]
        if motion is not None:
            cv.circle(view, (120 + 9 * motion, 190), 15, (150, 216, 235), -1)
            events.append(dict(id=42 if seq < 8 else 99, phase="trigger", event="continued", anchor=[3, 4, 26, 32]))
        if end:
            events.append(dict(id=42, phase="trigger", event="disappeared", reason="missing"))
            rows.append(dict(text="Shown · File", evidence=stamp, box=[23, 30, 121, 72]))
        binding.signals = SimpleNamespace(update=lambda *_: events)
        state = dict(_state(rows, seq), ms=ms, stream="test", epoch=1 if seq < 8 else 2, reset=reset)
        return binding.observe(view, state)

    frame(0)
    for i in range(5):
        assert not frame(i + 1, motion=i)
    frame(6, end=True)
    assert any(row["event"] == "event_example" for row in log)
    frame(7)
    assert not frame(8, reset="time_gap", visible=False)
    assert not frame(9)
    assert not frame(10, motion=0)
    for i in range(1, 5):
        possible = frame(10 + i, motion=i)
    if shift:
        assert not possible
    else:
        assert possible[0]["label"] == "file" and possible[0]["id"] == 99
        assert possible[0]["proof"]["evidence"]["example_id"] is None
