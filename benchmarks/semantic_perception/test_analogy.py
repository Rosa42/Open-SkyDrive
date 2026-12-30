from types import SimpleNamespace
from unittest.mock import patch

import numpy as np

if __package__:
    from . import analogy, agent
else:
    import analogy
    import agent


def test_inactive_comparison_reprobes_on_scene_change_deadline_or_other_proposal():
    match = analogy.Analogies({"drag": "match"}, lambda **k: None)
    screen = np.zeros((240, 320, 3), np.uint8)
    empty = dict(matches=[], ambiguous=[], dropped=0)
    assert match.due(screen, 100)
    match.observe(screen, frame(1), empty)
    assert not match.due(screen, 200)
    assert match.due(screen, 900)
    assert match.due(screen[:200], 200)
    assert match.due(np.full_like(screen, 110), 200)
    match.wake()
    assert match.due(screen, 210)
    source = dict(source=[1, 1, 5, 5], destination=[20, 20, 30, 30], score=0.99, reason="reciprocal")
    match.observe(screen, frame(3), dict(empty, matches=[source]))
    assert match.due(screen, 400)


def test_only_positive_matching_operations_are_authorized():
    assert analogy.extract(
        "Drag a token into its matching silhouette. Tap the tiles to cycle and match the example."
    ) == {"drag": "Drag a token into its matching silhouette", "click": "Tap the tiles to cycle and match the example"}
    for phrase in [
        "Do not drag to a match.",
        "Drag to a new panel.",
        "Tap to cycle until a sample arrives.",
        "If asked, drag each to a matching slot.",
        "Drag to a match only when allowed.",
    ]:
        assert not analogy.extract(phrase)


def frame(n, epoch=1):
    return dict(
        epoch=epoch, seq=n, ms=n * 100, phase="quiet", expires_ms=n * 100 + 150, objects=[], recent=[], reset=None
    )


def test_only_unambiguous_current_pair_can_be_consumed():
    a = analogy.Analogies({"drag": "move"}, lambda **k: None)
    pair = dict(source=[2, 3, 8, 9], destination=[10, 20, 24, 32], score=0.99, reason="reciprocal")
    rows = dict(matches=[pair], ambiguous=[], dropped=0)

    def observe(n, **kwargs):
        return a.observe(None, frame(n), dict(rows, **kwargs))

    assert not observe(1)
    assert not observe(2, ambiguous=[pair])
    assert not observe(3)
    match = observe(4)
    assert match["points"] == [[5, 6], [17, 26]]
    assert not observe(6)
    assert observe(7)
    a.receipt(match)
    assert not observe(8)
    assert not observe(9, matches=[])
    assert not observe(10)
    assert not observe(11)


def test_repeated_color_requires_measured_change_and_mismatch():
    a = analogy.Analogies({"click": "compare"}, lambda **k: None)

    def observe(n, bgr=(40, 50, 60), status="mismatch", stable_frames=2):
        row = dict(
            box=[1, 1, 11, 11],
            point=[6, 6],
            reference_bgr=[120, 120, 120],
            bgr=bgr,
            status=status,
            confidence=0.9,
            stable_frames=stable_frames,
        )
        report = dict(status="observed", reset=False, ms=n * 100, comparisons=[row])
        return a.observe(None, frame(n), None, report)

    assert not observe(1)
    item = observe(2)
    assert item["op"] == "click"
    a.receipt(item)
    assert not observe(3, (39, 54, 62))
    assert not observe(4, (120, 120, 120), "match")
    assert not observe(5, (120, 120, 110), "unknown")
    assert not observe(6, (230, 70, 60), stable_frames=1)
    assert observe(7, (230, 70, 60))
    assert not observe(8)


def test_unrelated_observer_does_not_steal_or_override_control():
    speech = SimpleNamespace(ready=True, sentences=[], update=lambda events: None)
    c = agent.Controller("Watch for changes.", None, None, speech)
    c.reference = object()
    c.contacts = SimpleNamespace(propose=lambda *args: dict(identity=(1, 1), value="a", box=[1, 2, 3, 4]), sent=set())
    c.stream = SimpleNamespace(feed=lambda *args: frame(1))

    def conflict(*args):
        c.proposed = dict(referent=1)
        return dict(op="click", source="relation")

    with patch.object(agent, "now", return_value=101):
        c._reference = lambda *args: None
        hit = c.tick(None, 100, [])
        assert hit["source"] == "contact"
        c.receipt(hit, sent=False)
        assert not c.contacts.sent
        c._reference = conflict
        assert not c.tick(None, 100, [])
        assert c.proposed is None
        c._reference = lambda *args: None
        c.contacts.propose = lambda *args: None
        assert not c.tick(None, 100, [])
    c.close()


def test_unmeasured_comparison_cannot_grant_an_uncontested_action():
    speech = SimpleNamespace(ready=True, sentences=[], update=lambda events: None)
    c = agent.Controller("Watch for changes.", None, None, speech)
    screen = np.zeros((240, 320, 3), np.uint8)
    empty = dict(matches=[], ambiguous=[], dropped=0)
    c.analogies = analogy.Analogies({"drag": "match"}, lambda **k: None)
    c.analogies.observe(screen, frame(1), empty)
    c.analogies.measure = lambda _: empty
    c.slots = object()
    c.stream = SimpleNamespace(feed=lambda image, ms: frame(ms // 100))

    def slot(*args):
        c.proposed = dict(slot=1)
        return dict(op="click", source="allocation")

    c._slots = slot
    try:
        with patch.object(agent, "now", return_value=201):
            assert not c.tick(screen, 200, [])
            assert c.proposed is None
            assert c.tick(screen, 300, [])["source"] == "allocation"
    finally:
        c.close()
