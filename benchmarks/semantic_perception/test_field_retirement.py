"""Changing just one condition can produce indistinguishable historical logs."""

import pytest

if __package__:
    from .test_field_pause import Study
else:
    from test_field_pause import Study


@pytest.mark.parametrize(
    "case, missing, reason, seq, next_offer",
    [
        ("unchanged", 5, None, None, 11),
        ("pixel_short", 4, None, None, 8),
        ("pixel_long", 5, "missing_fields", 7, None),
        ("audio_gap", 5, "speech_gap", 4, None),
        ("unverified", 5, "missing_fields", 7, None),
        ("verified", 5, None, None, 11),
    ],
)
def test_same_events_different_evidence(case, missing, reason, seq, next_offer):
    study = Study()
    form = study.form
    form.handled.add(5)
    exits = []

    def retire(kind, state, grid):
        exits.append((kind, state["seq"], len(form.sent - form.verified)))

    form.on_retire = retire
    if case in ("verified", "unverified"):
        token = ("assign", "Ash", "Rate", "17", 4)
        form.sent.add(token)
        form.written["Ash", "Rate"] = token
        if case == "verified":
            form.verified.add(token)
    for index in range(3, 3 + missing):
        if index == 4 and case.startswith("pixel"):
            study.image[48, 49, 0] = 1
        if index == 4 and case == "audio_gap":
            study.voice.discontinuities += 1
        assert study.tick(index, missing=True) is None
        study.image[48, 49, 0] = 0
    first = next((i for i in range(3 + missing, 9 + missing) if study.tick(i)), None)
    assert first == next_offer
    if reason:
        assert exits == [(reason, seq, int(case == "unverified"))]
        assert not form.targets
        assert [row["event"] for row in study.logs] == ["field_layout", "field_request", "field_layout"]
    else:
        assert not exits and len(form.targets) == 1
