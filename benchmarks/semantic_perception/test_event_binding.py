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
