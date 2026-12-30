"""Speech-only gate checks on synthetic partial revisions."""

from types import SimpleNamespace

import pytest

if __package__:
    from .background_speech import continuing_visual
    from .speech_context import SpeechContext
else:
    from background_speech import continuing_visual
    from speech_context import SpeechContext


def binding():
    return dict(heard="Ari, close", exclusions=["do not close", "Ren, close", "“close”"])


def voice(text, *, ready=False, final=False):
    return SimpleNamespace(ready=ready, sentences=[SimpleNamespace(text=text, final=final)])


@pytest.mark.parametrize(
    "text",
    [
        "another listener",
        "Ari, do not close",
        "Ari, please don’t close, leave it as is",
        "Ren, close the window",
        "Ren, close. You are on the other side",
        "Ren, don't close the cabinet",
        "Do not close. Leave it as is. Don't close.",
        "She mentioned the word close today",
        'She wrote "close" on a card',
    ],
)
def test_confirmed_exclusion_remains_valid_as_speech_continues(text):
    assert continuing_visual(voice(text), [binding()])


@pytest.mark.parametrize(
    "text",
    [
        "",
        "Ar",
        "Ari",
        "please close",
        "Ari, close",
        "Ari, please close the hatch",
        "Ari, don",
        "Ari, don't",
        "do not. close",
        "Ari, please. Do not close",
        "Do not close, Ar",
        "Ren, close the hatch. Ari",
        "Ren close, but",
        "Ren close, actu",
        "Ren close, actually carry on",
        "Ren close, I mean",
        "I mean, Ren close",
        "Do not close, now cl",
        "Ari, don't close. Close",
        "Ari close. Ren close",
        "do not close, Ari, please close",
        "Ari said the word close",
        'She said "close" then Ari, close',
        'She said "close',
    ],
)
def test_unresolved_prefix_unsafe_clause_and_corrections_veto_repetition(text):
    assert not continuing_visual(voice(text), [binding()])


def test_partial_cannot_authorize_or_cross_utterances():
    b = binding()
    assert not continuing_visual(SimpleNamespace(ready=False, sentences=[]), [b])
    assert not continuing_visual(voice("another listener", final=True), [b])
    assert not continuing_visual(voice("another listener", ready=True), [b])
    assert not continuing_visual(voice("another listener"), [])
    assert not continuing_visual(voice("another listener"), [dict(heard="")])
    assert not continuing_visual(voice("another listener"), [dict(heard="close")])
    assert not continuing_visual(voice("Ren close the window"), [b, dict(heard="Ren close")])
    assert not continuing_visual(voice("Ari don't close"), [dict(heard="Ari close")])
    assert not continuing_visual(voice("She said the word close"), [dict(heard="Ari close")])


def test_latest_partial_replaces_previous_exclusions_and_onset_suspends():
    speech = SpeechContext()

    def update(uid, rev, kind, text):
        speech.update([dict(utterance_id=uid, revision=rev, kind=kind, text=text, t0_ms=0, end_ms=rev * 50)])
        return continuing_visual(speech, [binding()])

    assert not update(1, 1, "onset", "")
    assert update(1, 2, "partial", "Ari don't close, leave it")
    assert not update(1, 3, "partial", "Ari close, leave it")
    assert update(1, 4, "partial", "Ren, close the window")
    assert not update(1, 5, "final", "Ren, close the window")
    assert not update(2, 1, "onset", "")
    assert not update(2, 2, "partial", "close the window")
