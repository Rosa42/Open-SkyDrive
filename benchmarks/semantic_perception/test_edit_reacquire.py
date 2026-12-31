"""An acknowledged handback ends a pause, but can never send an inherited edit."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import edit_steps
    from .speech_context import SpeechContext
    from .test_edit_handoff import event
    from .test_edit_handoff_projection import projected
    from .test_edit_handoff_replacement import replacement
else:
    import edit_steps
    from speech_context import SpeechContext
    from test_edit_handoff import event
    from test_edit_handoff_projection import projected
    from test_edit_handoff_replacement import replacement


@pytest.mark.parametrize("fault", [None, "duplicate_raw", "new_takeover", "silent_conflict", "negated"])
def test_return_requires_reacquisition_and_yields_to_a_new_takeover(fault):
    edits = edit_steps.Edits(dict(confirm="Save", toggle=True), lambda **kw: None)
    speech = SpeechContext()
    edits.previous = dict(uid=1)
    edits.pending = dict(uid=1)
    speech.update([event(1, "Hands off", 1, 65)])
    empty = dict(stream="screen", epoch=3, ms=100, seq=1, objects=[], phase="quiet")
    assert edits.observe(None, empty, speech) is None
    assert edits.paused and edits.pending is edits.previous is None
    speech.update([event(2, "", 180, 200, "onset")])

    def tick(state, packet, layout):
        stream, epoch, seq, ms, rows = packet
        sample = SimpleNamespace(stream=stream, epoch=epoch, seq=seq, ms=ms)
        edits.submit_text(sample, rows, len(rows))
        with patch.object(edit_steps, "analyze_controls", return_value=layout):
            assert edits.observe(None, state, speech) is None
        assert edits.pending is edits.previous is None and edits.forecast is None

    for seq in (7, 9):
        tick(*projected(seq))
    assert edits.handoff.confirmed and edits.paused
    state, packet, layout = replacement(fault, text="Enable the route")
    tick(state, packet, layout)
    assert edits.paused
    final = "Your turn, preserve our edits. Enable the route"
    speech.update([dict(event(2, final, 180, 2340), revision=2)])
    if fault == "new_takeover":
        state["objects"].append(dict(text="My turn"))
    tick(dict(state, seq=14, ms=2400), packet, layout)
    if fault:
        assert edits.paused and not edits.returned
        return
    assert not edits.paused and edits.returned and not edits.returned.readings
    assert edits.wait_reason == "reacquire_after_handback"
    speech.update([event(3, "My turn", 2401, 2420)])
    tick(dict(state, seq=15, ms=2450), packet, layout)
    assert edits.paused and not edits.returned
