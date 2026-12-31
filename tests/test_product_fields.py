"""Visible field transfer is usable from product code without a model provider or desktop."""

from concurrent.futures import Future
from dataclasses import replace
from unittest.mock import Mock

import pytest

pytest.importorskip("cv2")
pytest.importorskip("numpy")

from freefall.perception.fields import field_pause, field_transfer, spoken_fields  # noqa: E402
from freefall.perception.fields.speech_context import SpeechContext  # noqa: E402


GUIDE = "Use only requested fields. Select a cell, type the number, and press Enter."
ROWS = ["June", "Harbor"]
COLS = ["Cost", "Orders"]
VOICE = "Set the cost of Harbor to forty two."
ANSWER = dict(copy=[], assign=[dict(row_label="Harbor", column_label="Cost", value="42")], sum=[])


class Immediate:
    def submit(self, fn, *args):
        future = Future()
        future.set_result(fn(*args))
        return future


def request(complete):
    return field_transfer.Transfer(GUIDE, field_transfer.extract(GUIDE), lambda **kw: None, complete=complete)


def voice_event(kind, revision, text=VOICE):
    return dict(kind=kind, utterance_id=1, revision=revision, t0_ms=30, end_ms=400, text=text)


def test_independent_injected_parsers_and_rejected_mismatch():
    yes = Mock(return_value=ANSWER)
    wrong = Mock(return_value=dict(ANSWER, assign=[dict(ANSWER["assign"][0], value="24")]))
    first, second = request(yes), request(wrong)
    speech = SpeechContext()
    speech.update([voice_event("final", 1)])
    for form in (first, second):
        assert not form._hear(speech, Immediate(), ROWS, COLS)
        form._hear(speech, Immediate(), ROWS, COLS)
    assert first.targets["Harbor", "Cost"][2] == "42"
    assert not second.targets and second.unresolved
    for complete in (yes, wrong):
        complete.assert_called_once()
        context, schema, prompt = complete.call_args.args
        assert context["utterance"] == VOICE and context["row_labels"] == ROWS
        assert schema["additionalProperties"] is False and prompt


@pytest.mark.parametrize("revised", [False, True])
def test_speculative_parser_waits_for_unchanged_final_and_panel(revised):
    corrected = dict(ANSWER, assign=[dict(ANSWER["assign"][0], value="43")])
    complete = Mock(side_effect=[ANSWER, corrected])
    form = request(complete)
    form.audio_generation = 0
    form.since = 10
    form.fingerprint = tuple(ROWS), tuple(COLS)
    form.panel = field_pause.Panel(
        ("local", 640, 480, 0), 9, 0, 500, (0, 0, 300, 160), b"pixels", (("June",),), form.fingerprint
    )
    speech = SpeechContext()
    speech.update([voice_event("partial", 1)])
    for seq in range(1, 4):
        form.panel = replace(form.panel, seq=seq, ms=500 + 50 * seq)
        form.last_grid = form.panel.ms
        if seq == 2:
            text = VOICE.replace("two", "three") if revised else VOICE
            speech.update([voice_event("final", 2, text)])
        form._hear(speech, Immediate(), ROWS, COLS)
        if seq == 1:
            complete.assert_called_once()
        if seq < 3:
            assert not form.targets
    assert complete.call_count == (2 if revised else 1)
    assert form.targets["Harbor", "Cost"][2] == ("43" if revised else "42")
    assert not form.sent


def test_receipt_cannot_reuse_a_matching_value_seen_before_the_write():
    form = request(Mock(return_value=ANSWER))
    speech = SpeechContext()
    speech.update([voice_event("final", 1)])
    form._hear(speech, Immediate(), ROWS, COLS)
    form._hear(speech, Immediate(), ROWS, COLS)
    cell = dict(text="42", entry=False, box=(15, 20, 45, 50), center=(30, 35))
    fields = {("Harbor", "Cost"): cell}
    assert not form._match(fields, ROWS, COLS, [])
    cell["text"] = "14"
    offer = form._match(fields, ROWS, COLS, [])
    assert offer["token"] in form.verified
    form.receipt(offer)
    assert offer["token"] in form.sent and offer["token"] not in form.verified
    assert not form._match(fields, ROWS, COLS, [])
    assert offer["token"] not in form.verified
    cell["text"] = "42"
    assert not form._match(fields, ROWS, COLS, [])
    assert offer["token"] in form.verified


@pytest.mark.parametrize("approval", [True, False, 1, None])
def test_ranked_change_requires_explicit_boolean_approval(approval):
    phrase = "Among rows with unchanged cost, choose the entry with the greatest orders and add twelve to its cost."
    complete = Mock(return_value={"approve": approval})
    result = spoken_fields.extract(GUIDE, phrase, ROWS, COLS, complete=complete)
    complete.assert_called_once()
    assert bool(result) == (approval is True)
    if result:
        assert result["ranked"]["delta"] == 12


def test_parser_cannot_replace_the_visible_row_or_computed_delta():
    def altered(context, schema, prompt):
        candidate = context["candidate"]
        if "delta" in candidate:
            candidate["delta"] = 900
            return {"approve": True}
        context["row_labels"][1] = "Other"
        candidate["assign"][0]["row_label"] = "Other"
        return candidate

    rows = list(ROWS)
    assert not spoken_fields.extract(GUIDE, VOICE, rows, COLS, complete=altered)
    assert rows == ROWS
    phrase = "Among rows with unchanged cost, choose the entry with the greatest orders and add twelve to its cost."
    result = spoken_fields.extract(GUIDE, phrase, rows, COLS, complete=altered)
    assert result["ranked"]["delta"] == 12


def test_missing_model_callback_is_not_a_provider_fallback():
    with pytest.raises(TypeError, match="complete"):
        request(None)


@pytest.mark.parametrize("value", ["0", "10", "0.009", "1024.01", "=SUM(AA23:AA27)"])
def test_ascii_number_and_same_column_sum_syntax(value):
    assert field_transfer.safe_number(value)


@pytest.mark.parametrize("value", ["1٢", "0.４", "=SUM(D1:D2٣)", "=SUM(D1:E2)", "=2+3", "5\n", "-2", "", None])
def test_unsafe_or_non_ascii_input_is_not_numeric(value):
    assert not field_transfer.safe_number(value)


def test_invalid_reply_or_discontinuity_cannot_be_used():
    speech = SpeechContext()
    form = request(Mock(side_effect=TimeoutError))
    speech.update([voice_event("final", 1)])
    assert not form._hear(speech, Immediate(), ROWS, COLS)
    form._hear(speech, Immediate(), ROWS, COLS)
    assert not form.targets
    form.audio_generation = speech.discontinuities
    speech.update([dict(kind="gap", utterance_id=1)])
    assert form.observe(None, dict(ms=1000), speech, Immediate()) is None
    assert not form.targets and not form.sent and speech.current is None
