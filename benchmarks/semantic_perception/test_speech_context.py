"""Synthetic ASR packets distinguish a current utterance from useful history."""

import pytest

if __package__:
    from .speech_context import SpeechContext, Utterance
else:
    from speech_context import SpeechContext, Utterance


def event(uid, text="", *, kind="final", revision=1):
    return dict(kind=kind, text=text, utterance_id=uid, revision=revision, t0_ms=uid * 100, end_ms=uid * 100 + 50)


def test_blank_final_does_not_revive_last_nonempty_sentence():
    speech = SpeechContext()
    assert speech.ready and speech.current is None
    speech.update([event(1, "  first  ")])
    assert speech.current == Utterance(1, "first", 100, 150, True)
    assert speech.current is speech.latest_final
    speech.update([event(2, " \t ")])
    assert speech.ready and speech.current is None
    assert speech.latest_final.text == "" and speech.text == ["first"]
    revision = speech.revision
    speech.update([event(1, "late", revision=2), event(2, "duplicate", revision=2)])
    assert speech.current is None and speech.revision == revision


@pytest.mark.parametrize("kind,text", [("onset", ""), ("partial", ""), ("partial", "second")])
def test_unfinished_speech_suppresses_current_and_preserves_history(kind, text):
    speech = SpeechContext()
    speech.update([event(1, "first"), event(2, text, kind=kind)])
    assert not speech.ready and speech.current is None
    assert speech.text == (["first", text] if text else ["first"])
    if kind == "onset":
        assert speech.confirmed_before_onset is speech.sentences[0]
    speech.update([event(2, "correction", revision=2)])
    assert speech.current.text == "correction"
    assert speech.confirmed_before_onset is None


@pytest.mark.parametrize("kind", ["gap", "error"])
def test_discontinuity_invalidates_current_and_error_stays_closed(kind):
    speech = SpeechContext()
    speech.update([event(1, "first"), dict(kind=kind)])
    assert not speech.sentences and speech.current is None
    speech.update([event(2, "new")])
    if kind == "gap":
        assert speech.current.text == "new"
    else:
        assert not speech.ready and speech.current is None


def test_current_does_not_change_the_bounded_context():
    speech = SpeechContext()
    speech.update([event(i, str(i)) for i in range(1, 6)])
    assert speech.current is speech.sentences[-1]
    speech.update([event(6)])
    assert speech.current is None
    assert speech.text == ["3", "4", "5"]
