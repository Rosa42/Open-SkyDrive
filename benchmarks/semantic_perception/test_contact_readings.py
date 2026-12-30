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
