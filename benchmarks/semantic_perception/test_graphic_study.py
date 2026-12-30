"""Bounded delayed readback with synthetic observations. No real input or inference."""

from copy import deepcopy
from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import edit_steps as steps
    from .drag_result import DragProof
    from .graphic_study import GraphicStudy
    from .speech_context import SpeechContext
else:
    import edit_steps as steps
    from drag_result import DragProof
    from graphic_study import GraphicStudy
    from speech_context import SpeechContext


def build():
    image = np.full((160, 330, 3), 50, np.uint8)
    cv.rectangle(image, (32, 22), (72, 62), (180, 145, 60), -1)
    cv.line(image, (38, 31), (61, 47), (255, 21, 120), 3)
    after = np.full_like(image, 50)
    after[82:122, 224:264] = image[22:62, 32:72]
    old = dict(id=10, kind="placement", box=(2, 2, 307, 148), region=(22, 12, 82, 72), inspector="seal 5/6")
    new = dict(old, id=12, region=(214, 72, 274, 132))
    state = dict(stream="visible", epoch=2, seq=8, ms=820, objects=[])
    sent = dict(uid=3, request="Move seal right", option="Place seal", binding=old, action="place")
    voice = SpeechContext()
    voice.update([dict(kind="final", text=sent["request"], utterance_id=3, revision=2, t0_ms=100, end_ms=630)])
    proof = DragProof(image, state, old, [244, 102])
    study = GraphicStudy(proof, voice, sent)
    voice.update([dict(kind="onset", text="", utterance_id=4, revision=1, t0_ms=901, end_ms=938)])
    return after, sent, new, proof, study, voice


def frame(n):
    return dict(
        stream="visible",
        epoch=2,
        seq=n,
        ms=820 + (n - 8) * 160,
        phase="quiet",
        reset=None,
        objects=[dict(id=12, status="tracked", since=9)],
    )


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "correction",
        "new_request",
        "partial_empty",
        "same_batch_partial_empty",
        "gap",
        "pause",
        "blank_without_onset",
        "late_start",
        "one_batch",
        "no_packet",
        "inspector",
        "other_track",
        "missing",
        "origin",
        "surface",
        "shape",
        "birth",
        "reorder",
        "early_first",
        "wrong_stream",
        "second_silence",
        "skipped_blank_frame",
        "outside_deadline",
    ],
)
def test_only_unchanged_graphics_can_be_measured_during_silence(fault):
    after, sent, new, proof, study, voice = build()
    for n in range(10, 29):
        state, image, item = frame(n), after.copy(), dict(sent, binding=deepcopy(new), action="confirm")
        if fault == "blank_without_onset" or (fault == "late_start" and n < 25):
            continue
        if fault == "one_batch":
            stamp = (9, 980)
        elif fault == "early_first":
            stamp = (8, 810)
        else:
            stamp = n - 1, state["ms"] - 160
        if n == 20:
            if fault == "partial_empty":
                voice.update(
                    [dict(kind="partial", text="Actually", utterance_id=4, revision=2, t0_ms=901, end_ms=2210)]
                )
            if fault == "correction":
                item["request"] = "Move seal left"
            if fault == "pause":
                study.stop()
            if fault == "inspector":
                item["binding"]["inspector"] = "seal 6/6"
            if fault == "other_track":
                item["binding"]["id"] = 99
            if fault == "origin":
                image[22:62, 32:72] = after[82:122, 224:264]
            if fault == "missing":
                continue
            if fault == "surface":
                image[140, 25, 1] += 4
            if fault == "shape":
                item["binding"]["box"] = (3, 2, 307, 148)
            if fault == "birth":
                state["objects"][0]["since"] = 10
            if fault == "reorder":
                stamp = n, state["ms"]
            if fault == "wrong_stream":
                state["stream"] = "other"
            if fault == "gap":
                state["reset"] = "time_gap"
            if fault == "no_packet":
                stamp = None
        if study.listening(voice, state):
            study.observe(image, state, item, stamp)
        assert not study.readback(image, state, new)
        assert proof.stationary is None
    events = []
    if fault == "same_batch_partial_empty":
        events.append(dict(kind="partial", text="actually", utterance_id=4, revision=2, t0_ms=901, end_ms=3940))
    events.append(
        dict(
            kind="final",
            text="Switch" if fault == "new_request" else "",
            utterance_id=4,
            revision=3,
            t0_ms=901,
            end_ms=4000,
        )
    )
    voice.update(events)
    state = frame(29)
    if fault == "second_silence":
        voice.update([dict(kind="final", text="", utterance_id=5, revision=1, t0_ms=4000, end_ms=4010)])
    if fault == "skipped_blank_frame":
        state = frame(30)
    if fault == "outside_deadline":
        state["ms"] = 7250
    study.endpoint(voice, state)
    assert bool(study.readback(after, state, new)) == (fault == "none")
    if fault == "none":
        for n in (30, 31, 32):
            study.endpoint(voice, frame(n))
            assert study.readback(after, frame(n), new)
        voice.update([dict(kind="onset", text="", utterance_id=5, revision=1, t0_ms=4700, end_ms=4750)])
        assert not study.listening(voice, frame(33))
        assert not study.readback(after, frame(33), new)
        assert proof.stationary is None


@pytest.mark.parametrize(
    "failure",
    [
        "none",
        "not_sent",
        "receipt_changed",
        "switch_at_onset",
        "new_button",
        "moved_button",
        "meter_change",
        "partial_packet",
        "other_instruction",
        "control_given_up",
        "different_request",
        "partial_then_blank",
        "blank_stale",
        "after_blank_moved_button",
        "after_blank_surface",
        "undecoded_gap",
        "dropped_onset",
        "interrupted",
    ],
)
def test_only_new_panel_after_an_empty_endpoint_can_allow_a_stable_confirmation(monkeypatch, failure):
    after, sent, new, _, _, _ = build()
    before = np.full_like(after, 50)
    before[22:62, 32:72] = after[82:122, 224:264]
    sent.update(target=10, box=sent["binding"]["region"], label=sent["option"], points=[[52, 42], [244, 102]])
    voice = SpeechContext()
    voice.update([dict(kind="final", text=sent["request"], utterance_id=3, revision=2, t0_ms=100, end_ms=630)])
    recorder = steps.Edits(dict(confirm="Accept", placement=dict(movable=True)), lambda **_: None)
    confirmed = []
    for n in range(7, 34):
        state = frame(n)
        if n < 9:
            state["objects"] = [dict(id=10, status="tracked", since=1)]
        if n == 9:
            voice.update([dict(kind="onset", text="", utterance_id=4, revision=1, t0_ms=901, end_ms=938)])
        if n == 29:
            if failure == "partial_then_blank":
                voice.update([dict(kind="partial", text="Wait", utterance_id=4, revision=2, t0_ms=901, end_ms=3950)])
            voice.update([dict(kind="final", text="", utterance_id=4, revision=3, t0_ms=901, end_ms=4000)])
        if (failure == "undecoded_gap" and n == 20) or (failure == "dropped_onset" and n == 9):
            continue
        if n == 20 and failure == "interrupted":
            state["reset"] = "gap"
        current = (before if n < 9 else after).copy()
        if n == 30 and failure == "after_blank_surface":
            current[110, 43, 0] += 8
        seq = min(n - 1, 29) if failure == "blank_stale" else n - 1
        clock = dict(seq=seq, ms=frame(seq)["ms"])
        sample = SimpleNamespace(**clock, stream=state["stream"], epoch=state["epoch"])
        rows = [
            dict(text="Move", box=[105, 5, 200, 25]),
            dict(text="seal right", box=[105, 30, 245, 50]),
            dict(text="Accept", box=[115, 135, 195, 165]),
            dict(text="5/6", box=[22, 128, 70, 161]),
        ]
        if failure == "meter_change" and n == 20:
            rows[-1]["text"] = "6/6"
        if (failure == "switch_at_onset" and n == 9) or (failure == "different_request" and n == 20):
            rows[1]["text"] = "seal left"
        if failure == "other_instruction" and n == 20:
            rows.append(dict(text="Rotate this", box=[340, 145, 480, 200]))
        if failure == "control_given_up" and n == 20:
            rows.append(dict(text="My turn", box=[340, 145, 480, 200]))
        if (failure == "moved_button" and n == 20) or (failure == "after_blank_moved_button" and n == 30):
            rows[2]["box"] = [218, 135, 298, 165]
        objects = [
            dict(**row, id=i, status="observed", since=2, evidence={"text": dict(clock)})
            for i, row in enumerate(rows, 110)
        ]
        state["objects"].extend(objects)
        recorder.submit_text(sample, rows, len(rows) - int(failure == "partial_packet" and n == 20))
        button = dict(
            text="Accept",
            id=52 if failure == "new_button" and n == 20 else 44,
            score=0.95,
            box=rows[2]["box"],
            text_ids=[112],
            group=None,
            selected=False,
        )
        layout = dict(
            regions=[[100, 0, 300, 100]],
            controls=[button],
            paragraphs=[dict(text="Move " + rows[1]["text"], box=[105, 5, 245, 50], text_ids=[110, 111], region=0)],
        )
        result = (
            dict(sent)
            if n <= 8
            else dict(sent, action="confirm", target=button["id"], box=button["box"], label=button["text"], binding=new)
        )
        monkeypatch.setattr(steps, "analyze_controls", lambda *_, value=layout: value)
        monkeypatch.setattr(steps, "placement_proposal", lambda *_, value=result: value)
        proposal = recorder.observe(current, state, voice)
        if n == 8:
            assert proposal and proposal["action"] == "place"
            if failure != "not_sent":
                if failure == "receipt_changed":
                    proposal["points"] = [[52, 42], [235, 105]]
                recorder.receipt(proposal)
        elif n < 29:
            assert proposal is None and not recorder.early_confirmation
            if recorder.drag_proof:
                assert recorder.drag_proof.stationary is None
        elif proposal:
            assert proposal["action"] == "confirm" and voice.ready
            confirmed.append(n)
            recorder.receipt(proposal)
    assert confirmed == ([32] if failure == "none" else [])
