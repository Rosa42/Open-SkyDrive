from types import SimpleNamespace
from unittest.mock import patch
import pytest
from freefall.perception import aligned_values

if __package__:
    from . import field_transfer as ft
    from .test_copy_observation import scene
    from .speech_context import SpeechContext
else:
    import field_transfer as ft
    from test_copy_observation import scene
    from speech_context import SpeechContext


def example(*, forecast=True):
    speech = SpeechContext()
    speech.update([dict(kind="final", utterance_id=1, revision=1, text="Copy size", t0_ms=5, end_ms=50)])
    form = ft.Transfer(
        "Use the supplied form.", dict(action="Enter a value", sums=False, finish=None), lambda **e: None
    )
    if forecast:
        form.forecast_enabled = True
    rows, cols = ["Oak", "Fir", "Ash"], ["Size", "Price"]
    form.fingerprint = tuple(rows), tuple(cols)
    form.handled.add(1)
    form._update(dict(copy=["Size"]), speech.current, rows, cols)
    return form, speech


def step(form, speech, n=3, *, fault="", alter=lambda state: None):
    state, fields, grid, img = scene(n, fault=fault)
    alter(state)
    with (
        patch.object(ft, "analyze_table", return_value=grid) as measure,
        patch.object(aligned_values, "locate", wraps=aligned_values.locate) as aligned,
    ):
        result = form.observe(img, state, speech, None)
    assert measure.call_count <= 1
    assert aligned.call_count <= 1
    return result


def projected(row, value):
    return dict(kind="copy", row=row, column="Size", value=value, voice=1, utterance="Copy size")


def test_default_path_never_projects_and_returns_identical_offer():
    off, original = example(forecast=False)
    on, active = example()
    assert off.forecast_enabled is False
    with (
        patch.object(off, "_forecast", side_effect=AssertionError("disabled projection")),
        patch.object(off, "_match", wraps=off._match) as match,
    ):
        for n in (3, 4):
            assert step(off, original, n) == step(on, active, n)
            assert off.forecast is None
            assert on.forecast
            assert off.verified == on.verified
            assert off.sent == on.sent
    assert match.call_count == 2 and all(not call.kwargs for call in match.call_args_list)
    on.forecast_enabled = False
    assert step(on, active, 5)
    assert on.forecast is None


def test_projection_describes_visible_text_only_and_never_approves_sends_or_marks_next_done():
    form, speech = example()
    assert form.forecast is None
    assert step(form, speech) is None
    assert form.forecast == (projected("Fir", "27"), None)
    form.forecast[0]["value"] = "99"
    offer = step(form, speech, 4)
    assert offer["row"] == "Fir" and offer["value"] == "27"
    assert form.forecast == (projected("Fir", "27"), projected("Ash", "56"))
    assert form.verified == {("copy", "Oak", "Size", "8", 1)}
    assert not form.sent and not form.written and not form.dispatched
    form.forecast[0]["value"] = "100"
    assert offer["value"] == "27"
    assert step(form, speech, 5)["row"] == "Fir"
    assert not form.sent


@pytest.mark.parametrize(
    "fault", ["source_duplicate", "source_epoch", "source_track", "target_ink", "expired", "grid_clock"]
)
def test_weak_or_inconsistent_current_evidence_cannot_prepare(fault):
    form, speech = example()
    step(form, speech)
    assert form.forecast
    step(form, speech, 4, fault=fault)
    assert form.forecast is None


@pytest.mark.parametrize("fault", ["missing", "duplicate", "epoch", "value"])
def test_second_copy_has_its_own_observation_and_no_authority(fault):
    form, speech = example()
    step(form, speech)

    def alter(state):
        rows = state["objects"]
        source = next(o for o in rows if o["text"] == "56")
        if fault == "missing":
            rows.remove(source)
        elif fault == "duplicate":
            rows.append(dict(source, id=900))
        elif fault == "epoch":
            source["evidence"]["text"]["epoch"] = 999
        else:
            source["text"] = "57"

    offer = step(form, speech, 4, alter=alter)
    assert offer["row"] == "Fir"
    assert form.forecast == (projected("Fir", "27"), projected("Ash", "57") if fault == "value" else None)


def test_moving_value_cannot_borrow_previous_stability():
    form, speech = example()
    step(form, speech)
    assert step(form, speech, 4, fault="source_value") is None
    assert form.forecast == (projected("Fir", "28"), None)


@pytest.mark.parametrize(
    "fault", ["onset", "empty", "reset", "pending", "deferred", "unresolved", "overflow", "gap", "unverified"]
)
def test_clear_every_observation_even_on_loss_of_authority(fault):
    form, speech = example()
    step(form, speech)
    assert form.forecast
    if fault in ("onset", "empty", "gap"):
        kind = {"onset": "onset", "empty": "final", "gap": "gap"}[fault]
        speech.update([dict(kind=kind, utterance_id=2, revision=1, text="", t0_ms=380, end_ms=390)])
    elif fault == "unverified":
        form.sent.add(("copy", "Ash", "Price", "13", 1))
    elif fault in ("pending", "deferred", "unresolved", "overflow"):
        setattr(form, fault, True)
    with patch.object(form, "_hear", return_value=True):
        step(form, speech, 2 if fault == "reset" else 4)
    assert form.forecast is None


def test_decision_input_is_identical_to_existing_choice_text():
    form, _ = example()
    item = projected("Fir", "27")
    assert ft.decision_input(form.plan, item) == (
        "Enter a value\nCopy size\nThe same row and column identify exactly one readable source and one empty destination. Current row: Fir. Proposed Size: 27.",
        {
            "apply": "Copy the observed number into the matching row of Size and confirm with Enter",
            "wait": "Wait if the request, displayed numbers or destination remain unclear",
        },
    )
    calls = []

    def choose(prompt, menu):
        calls.append((prompt, menu))
        return SimpleNamespace(choice="wait", needs_review=True, confidence=0.5, route="model", latency_ms=1.23)

    for kind in ("copy", "assign", "adjust", "sum", "refresh", "finish"):
        offer = dict(item, kind=kind, calculation="1 + 26", label="Submit", status="Done", count=4)
        plan = dict(form.plan, finish=("Submit", "call"))
        assert ft.choose(SimpleNamespace(choose=choose), plan, offer)["review"]
        assert calls[-1] == ft.decision_input(plan, offer)
