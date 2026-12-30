"""No policy or device. Direct text, a fresh panel and an empty speech endpoint."""

from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import edit_steps as steps
    from .speech_context import SpeechContext
    from .test_text_drag import scene
else:
    import edit_steps as steps
    from speech_context import SpeechContext
    from test_text_drag import scene


def collect(fault=None):
    speech = SpeechContext()
    request = "Move the stamp down"
    speech.update([dict(kind="final", utterance_id=1, revision=2, text=request, t0_ms=120, end_ms=790)])
    edits = steps.Edits(dict(confirm="Apply", placement={"objects": []}), lambda **_: None)
    command = dict(text=request, box=[65, 2, 280, 11])
    button = dict(text="Apply", box=[184, 280, 258, 294])
    commit = dict(button, id=61, score=0.96, group=None, selected=None, text_ids=[31])
    layout = dict(
        paragraphs=[dict(command, text_ids=[30], region=0)],
        regions=[[50, 0, 310, 12]],
        controls=[commit],
    )
    end = 30 if fault and fault.startswith("early") else 60 if fault == "deadline" else 42
    offers = []
    for n in range(9, end + 5):
        if n == 11 and fault != "no_onset":
            speech.update([dict(kind="onset", utterance_id=2, revision=1, text="", t0_ms=1050, end_ms=1060)])
        if n == 27 and fault in ("partial", "early_partial"):
            speech.update([dict(kind="partial", utterance_id=2, revision=2, text="Wait", t0_ms=1050, end_ms=2600)])
        if n == 28 and fault == "gap":
            speech.update([dict(kind="gap", utterance_id=2)])
        if n == end:
            updates = []
            if fault == "early_same_batch":
                updates.append(dict(kind="partial", utterance_id=2, revision=2, text="Wait", t0_ms=1050, end_ms=2800))
            updates.append(
                dict(
                    kind="final",
                    utterance_id=4 if fault == "another_voice" else 2,
                    revision=3,
                    text="Stop" if fault == "new_request" else "",
                    t0_ms=1051 if fault == "changed_onset" else 1050,
                    end_ms=n * 100 - 21,
                )
            )
            speech.update(updates)
        if n == end + 1 and fault in ("late_speech", "late_correction"):
            speech.update([dict(kind="onset", utterance_id=3, revision=1, text="", t0_ms=n * 100 - 30, end_ms=n * 100)])
        if n == end + 2 and fault == "late_correction":
            speech.update(
                [dict(kind="final", utterance_id=3, revision=2, text="Stop", t0_ms=n * 100 - 130, end_ms=n * 100)]
            )
        if n == 34 and fault == "dropped":
            continue
        moved = n > 10
        stamp = n - 1 if not moved else 11 + 4 * ((n - 12) // 4)
        if fault == "no_post_blank" and n > end:
            stamp = 39
        if fault == "no_fourth" and 31 <= stamp <= 39:
            stamp = 27
        frame, state, binding = scene(moved, n, n * 100, stamp=(stamp, stamp * 100))
        state.update(phase="quiet", expires_ms=n * 100 + 100)
        if fault == "surface" and n == 34:
            frame[77, 93, 1] += 6
        if fault == "late_surface" and n == 45:
            frame[77, 93, 1] += 6
        if fault == "late_identity" and n == 45:
            binding["id"] = state["objects"][0]["id"] = 101
        if fault == "identity" and n == 34:
            binding["id"] = state["objects"][0]["id"] = 101
        if fault == "reset" and n == 34:
            state["reset"] = "gap"
        if fault == "bad_age" and n == 34:
            state["objects"][0]["evidence"]["text"]["ms"] -= 1500
        text = dict(command, text="Hands off" if fault == "pause" and n == 34 else request)
        rows = [text, button, dict(text=binding["caption"], box=state["objects"][0]["box"])]
        for i, row in enumerate(rows[:2], 30):
            state["objects"].append(
                dict(row, status="observed", id=i, since=1, evidence=dict(text=dict(seq=stamp, ms=stamp * 100)))
            )
        if not edits.readings or stamp > edits.readings[2]:
            packet = SimpleNamespace(stream="view", epoch=3, seq=stamp, ms=stamp * 100)
            edits.submit_text(packet, rows, len(rows) - (fault == "incomplete" and stamp == 31))
        if fault == "bad_control" and n == 34:
            state["objects"][-1]["evidence"]["text"]["seq"] -= 1
        if fault == "late_control" and n == 45:
            state["objects"][-1]["evidence"]["text"]["seq"] -= 1
        item = dict(
            uid=1,
            request=request,
            option="Move down",
            binding=binding,
            action="confirm" if moved else "place",
            target=61 if moved else binding["id"],
            label="Apply" if moved else "Place stamp",
            box=button["box"] if moved else binding["region"],
            reason="directly visible",
        )
        if not moved:
            item["points"] = [[135, 69], [275, 222]]
        if n == 34 and fault == "wrong_request":
            item["request"] = "Move the stamp left"
        if n == 11 or n == 34 and fault == "missing":
            item = None
        with (
            patch.object(steps, "analyze_controls", return_value=layout),
            patch.object(steps, "placement_proposal", return_value=item),
        ):
            result = edits.observe(frame, state, speech)
        if n == 10:
            assert result and result["action"] == "place"
            edits.receipt(result)
        if n > 10 and result:
            if n <= end:
                assert fault == "no_onset"
            else:
                offers.append((n, result["action"]))
        if n > 10 and not speech.ready:
            assert not result and not edits.early_confirmation
    return offers


def test_recheck_during_silence_requires_fresh_packet_after_endpoint():
    assert collect() == [(45, "confirm"), (46, "confirm")]


def test_early_endpoint_keeps_the_prior_proof_without_relying_on_a_second_pair():
    assert collect("early") == [(33, "confirm"), (34, "confirm")]


@pytest.mark.parametrize(
    "fault",
    """deadline partial gap another_voice changed_onset new_request dropped no_post_blank no_fourth
    surface identity reset bad_age pause incomplete bad_control wrong_request missing
    late_speech late_correction late_surface late_identity late_control early_partial early_same_batch""".split(),
)
def test_no_continuation_after_any_conflict(fault):
    assert not collect(fault)
