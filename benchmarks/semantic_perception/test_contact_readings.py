"""Local caption checks and explicit turn prerequisites on synthetic controls."""

from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import contact_action as contact
else:
    import contact_action as contact


def sample(monkeypatch, responses):
    mark = [20, 40, 38, 62]
    image = np.full((140, 240, 3), 219, np.uint8)
    cv.putText(image, "A", (22, 58), 0, 0.48, (15, 15, 15), 2)
    group = [dict(surface=[8, 15, 60, 85], label_boxes=[mark])]
    monkeypatch.setattr(contact, "measure", lambda _: group)
    engine = SimpleNamespace(recognize=lambda crops: responses if crops else [])
    return image, engine, group


def test_unique_compatible_views_and_no_duplicate_annotations(monkeypatch):
    image, engine, group = sample(monkeypatch, [("a", 0.95), ("A", 0.91)])
    seen = contact.reread(image, [], engine)
    assert len(seen) == 1 and seen[0]["confidence"] == 0.91 and seen[0]["box"] == [20, 40, 38, 62]
    old = [dict(seen[0], text="B")]
    assert contact.reread(image, old, engine) == old
    group[0]["label_boxes"].append([41, 40, 50, 50])
    assert not contact.reread(image, [], engine)


@pytest.mark.parametrize("alternative", [("W", 0.95), ("a", 0.41), ("Reset", 0.96), ("", 0.99)])
def test_conflicting_reading_stays_unknown(monkeypatch, alternative):
    image, engine, _ = sample(monkeypatch, [("a", 0.95), alternative])
    assert contact.reread(image, [], engine) == []


def test_current_turn_is_required_in_alternating_interactions():
    c = contact.Contacts(
        dict(selection="respond", review=False), lambda **kw: None, "Listen during your partner's turn."
    )
    row = dict(text="Your turn", status="tracked", evidence={"text": {"seq": 8, "ms": 1400}})
    state = dict(objects=[row], ms=1500, seq=9)
    assert c.active(state)
    for text in ("Wait", "Listen", "End", "Replay", "Preview", "Partner's turn", "Countdown"):
        assert not c.active(dict(state, objects=[dict(row, text=text)]))
    assert not c.active(dict(state, objects=[row, dict(row, text="Wait")]))
    assert not c.active(dict(state, ms=2700))
    assert not c.active(dict(state, seq=6))
    assert not c.active(dict(state, objects=[]))


@pytest.mark.parametrize(
    "clause",
    [
        "When a dot crosses a key, press its letter",
        "Press the matching key or click the label when the marker reaches it",
        "When a cursor reaches a control, click it or press its number",
        "Press (or click) the corresponding letter key as the cursor touches the control",
        "Press the indicated digit on your keyboard when the marker arrives",
        "When the pointer reaches an on-screen label, press its key or click the label",
        "Press the matching letter when the cursor reaches the on-screen label",
    ],
)
def test_only_an_explicit_keyboard_alternative_can_be_enabled(clause):
    assert contact.requirement(clause + ".") == clause
    for selection, review, enabled in (("respond", False, True), ("wait", False, False), ("respond", True, False)):
        observer = contact.Contacts(dict(selection=selection, review=review), lambda **kw: None, clause)
        assert observer.enabled is enabled


@pytest.mark.parametrize(
    "instructions",
    [
        "",
        "Click the label when the marker reaches it.",
        "Tap the key when the cursor touches it.",
        "Press the label when the cursor touches it.",
        "When a marker crosses a key, press the mouse button.",
        "When a marker reaches a key, press the key with your mouse.",
        "With the mouse, press its key as the pointer reaches a button.",
        "Use the touchpad to press the key when an icon touches it.",
        "Only use the mouse. Press the matching key when the marker reaches it.",
        "Press a key to start, then click a label when a marker reaches it.",
        "When a marker reaches a key, click the label and press the key.",
        "When a marker reaches a key, click the label and press its key or tap it.",
        "Mouse only. Press the matching key when the marker reaches it.",
        "When the marker reaches a label, press the key with the trackpad.",
        "When the marker reaches a label, don't press its key.",
        "Never use the keyboard. Press the matching key when a marker reaches it.",
        "When the marker reaches a key, press its letter only if the border is visible.",
    ],
)
def test_non_keyboard_or_unconfirmed_instructions_cannot_gain_a_keyboard_grant(instructions):
    assert contact.requirement(instructions) is None
    observer = contact.Contacts(dict(selection="respond", review=False), lambda **kw: None, instructions)
    assert not observer.enabled


def test_empty_instructions_allow_observation_counts_but_no_proposals():
    observer = contact.Contacts(dict(selection="respond", review=False), lambda **kw: None)
    observer.stream = SimpleNamespace(feed=lambda *_: dict(reset=False, events=[{}]))
    assert observer.propose(None, {}, lambda: 0) is None


@pytest.mark.parametrize("message", ["Stop", "WAIT!", "Paused.", "Listen", "Preview"])
def test_fresh_veto_applies_even_without_an_alternating_turn_rule(message):
    clause = "When the cursor reaches a control, press its letter."
    observer = contact.Contacts(dict(selection="respond", review=False), lambda **kw: None, clause)
    veto = dict(text=message, status="observed", evidence={"text": {"seq": 6, "ms": 1300}})
    go = dict(veto, text="Go")
    state = dict(ms=1500, seq=8, objects=[go, veto])
    assert not observer.active(state)
    assert not observer.active(dict(state, objects=[veto, go]))
    assert observer.active(dict(state, objects=[]))
    assert observer.active(dict(state, ms=2500))
    assert observer.active(dict(state, seq=5))
    observer.stream = SimpleNamespace(feed=lambda *_: dict(reset=False, events=[{}]))
    assert observer.propose(None, dict(state, expires_ms=1600), lambda: 1530) is None
    assert observer.counts == {"turn_unconfirmed": 1}


@pytest.mark.parametrize("future", ["Up next", "Coming soon", "Next:", "Later", "Upcoming", "Afterwards"])
def test_future_turn_must_not_be_treated_as_current(future):
    c = contact.Contacts(dict(selection="respond", review=False), lambda **kw: None, "Alternate turns.")
    now = dict(text="Your turn", status="tracked", evidence={"text": {"seq": 10, "ms": 1000}})
    later = dict(now, text=future)
    for objects in ([now, later], [later, now]):
        assert not c.active(dict(seq=11, ms=1100, objects=objects))
    old = dict(later, evidence={"text": {"seq": 1, "ms": 100}})
    assert c.active(dict(seq=11, ms=1100, objects=[now, old]))
