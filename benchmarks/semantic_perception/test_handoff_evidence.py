"""Synthetic captions only. A layout de-duplication is never a second reading."""

from copy import deepcopy
from types import SimpleNamespace

import pytest

if __package__:
    from . import edit_steps as steps
    from .speech_context import SpeechContext
else:
    import edit_steps as steps
    from speech_context import SpeechContext


def picture(seq, dash="-"):
    stamp = dict(seq=seq, ms=seq * 100)
    head = dict(text=f"Your turn {dash}", box=[10, 22, 121, 40])
    rows = [
        head,
        dict(text="keep my changes", box=[10, 43, 150, 61]),
    ]
    direct = [dict(row, id=i, status="observed", evidence=dict(text=stamp)) for i, row in enumerate(rows)]
    parent = dict(
        id=15, text=head["text"], status="tracked", box=[4, 12, 160, 64],
        evidence=dict(text=stamp, moving_text=stamp), text_rows=[deepcopy(head)],
    )
    state = dict(
        stream="private", epoch=1, phase="quiet", seq=seq + 1, ms=seq * 100 + 100,
        objects=[parent, *direct],
    )
    return state, rows


@pytest.mark.parametrize("dash", ["-", "–", "—"])
def test_exact_live_projection_only_disappears_from_layout(dash):
    state, _ = picture(7, dash)
    before = deepcopy(state)
    view = steps.edit_view(state)
    assert not view["objects"][0]["text"]
    assert view["objects"][0]["id"] == 15 and view["objects"][1:] == state["objects"][1:]
    assert state == before


@pytest.mark.parametrize("fault", [
    "dash", "case", "position", "seq", "stamp", "multiple", "variant", "missing", "projection_only",
    "shared_child", "other_track", "not_direct", "same_id",
])
def test_a_common_index_never_proves_a_duplicate(fault):
    state, _ = picture(7, "—")
    parent, head, _ = state["objects"]
    if fault == "dash":
        head["text"] = "Your turn -"
    if fault == "case":
        head["text"] = "your turn —"
    if fault == "position":
        parent["text_rows"][0]["box"][0] += 1
    if fault in ("seq", "stamp"):
        head["evidence"] = dict(text=dict(seq=6 if fault == "seq" else 7, ms=700 if fault == "seq" else 699))
    if fault in ("multiple", "variant"):
        state["objects"].append(dict(head, id=22, text=head["text"] if fault == "multiple" else "Your turn -"))
    if fault == "shared_child":
        state["objects"].append(dict(parent, id=17))
    if fault == "other_track":
        state["objects"].append(dict(head, id=17, status="tracked"))
    if fault == "not_direct":
        head["text_rows"] = deepcopy(parent["text_rows"])
    if fault == "same_id":
        head["id"] = parent["id"]
    if fault == "missing":
        state["objects"].remove(head)
    if fault == "projection_only":
        head["evidence"] = dict(moving_text=dict(seq=7, ms=700))
    assert steps.edit_view(state) == state


def voice(uid, text, start, end, kind="final"):
    return dict(kind=kind, utterance_id=uid, revision=1, text=text, t0_ms=start, end_ms=end)


def session(monkeypatch):
    log = []
    edits = steps.Edits(dict(confirm="Submit"), lambda **ev: log.append(ev))
    speech = SpeechContext()
    speech.update([voice(1, "Hands off", 20, 90)])
    state, _ = picture(0)
    state["objects"] = []
    assert edits.observe(None, state, speech) is None and edits.paused
    speech.update([voice(2, "", 150, 155, "onset")])

    def analyze(image, objects):
        visible = [obj for obj in objects if obj["text"]]
        return dict(
            controls=[], regions=[[0, 0, 170, 70]],
            paragraphs=[dict(text=" ".join(o["text"] for o in visible),
                             region=0, text_ids=[o["id"] for o in visible])],
        )

    monkeypatch.setattr(steps, "analyze_controls", analyze)

    def tick(seq, *, read=True, conflict=False, incomplete=False):
        state, rows = picture(seq)
        if conflict:
            rows.append(dict(text="Unrelated", box=[2, 2, 10, 10]))
        if read:
            sample = SimpleNamespace(stream="private", epoch=1, seq=seq, ms=seq * 100)
            edits.submit_text(sample, rows, len(rows) - int(incomplete))
        assert edits.observe(None, state, speech) is None

    return edits, speech, log, tick


def test_two_independent_reads_and_one_final_restore_only_participation(monkeypatch):
    edits, speech, log, tick = session(monkeypatch)
    tick(2)
    tick(3, read=False)
    assert edits.paused and not edits.handoff.confirmed
    tick(4)
    assert edits.paused and edits.handoff.confirmed
    speech.update([dict(voice(2, "Your turn, keep my changes. Pick a chart", 150, 510), revision=2)])
    tick(5, read=False)
    assert not edits.paused and not edits.sent and edits.pending is None and 2 in edits.done
    assert log[-1]["reason"] == "reacquire_after_handback"


def test_only_redacted_transitions_and_never_resume_across_gap(monkeypatch):
    edits, speech, log, tick = session(monkeypatch)
    tick(2, incomplete=True)
    tick(3, incomplete=True)
    tick(4, conflict=True)
    tick(5, conflict=True)
    tick(6)
    tick(7)
    speech.update([dict(voice(2, "Your turn, retain my work", 150, 810), revision=2)])
    tick(8, read=False)
    speech.update([voice(3, "", 820, 910, "gap")])
    tick(9)
    speech.update([voice(4, "Pick a chart", 920, 1010)])
    tick(10)
    assert edits.paused and not edits.sent
    events = [e for e in log if e["event"] == "edit_handoff_wait"]
    assert events == [
        dict(event="edit_handoff_wait", seq=n, reason=reason)
        for n, reason in [
            (3, "await_read"), (5, "panel_unbound"), (7, "need_second_read"),
            (8, "await_final"), (9, "voice_mismatch"), (10, "scope_changed"),
        ]
    ]


def test_captures_earlier_than_the_final_onset_do_not_transfer_control(monkeypatch):
    edits, speech, log, tick = session(monkeypatch)
    tick(2)
    tick(4)
    speech.update([dict(voice(2, "Your turn, keep my changes", 310, 520), revision=2)])
    tick(5, read=False)
    tick(6, read=False)
    assert edits.paused and not edits.sent
    assert [e for e in log if e.get("reason") == "voice_timing"] == [
        dict(event="edit_handoff_wait", reason="voice_timing", seq=6)
    ]
