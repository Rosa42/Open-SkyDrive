from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import edit_steps as steps
    from .speech_context import SpeechContext
else:
    import edit_steps as steps
    from speech_context import SpeechContext


def event(uid, text, onset, end, kind="final"):
    return dict(kind=kind, utterance_id=uid, text=text, revision=1, t0_ms=onset, end_ms=end)


@pytest.mark.parametrize(
    "fault",
    [
        "ok",
        "no_comma",
        "no_comma_negated",
        "no_comma_quoted",
        "no_comma_conditional",
        "no_comma_missing_word",
        "lingering",
        "delivery_lag",
        "single",
        "duplicate",
        "partial",
        "gap",
        "source",
        "late",
        "stale",
        "earlier",
        "negated",
        "quoted",
        "condition",
        "extra",
        "different",
        "revoke",
        "competing",
        "incomplete",
    ],
)
def test_spoken_handoff_requires_two_live_panel_reads_and_same_utterance(fault):
    speech = SpeechContext()
    edits = steps.Edits(dict(confirm="Commit"), lambda **ev: None)
    header = "Collaborator"
    capture = "Your turn — preserve my edits"
    text = "Your turn, preserve my edits. Enable notes"
    if fault.startswith("no_comma"):
        text = text.replace(", ", " ")
    if fault == "no_comma_negated":
        text = "Not " + text
    if fault == "no_comma_quoted":
        text = "They said " + text
    if fault == "no_comma_conditional":
        text = text.replace(" preserve", " if ready preserve")
    if fault == "no_comma_missing_word":
        text = text.replace(" my ", " ")
    if fault == "negated":
        text = "Not " + text
    if fault == "quoted":
        text = '"' + text + '"'
    if fault == "condition":
        text = text.replace(". Enable", " if you agree. Enable")
    if fault == "different":
        text = text.replace("preserve", "keep")
    layout = dict(controls=[], regions=[[0, 0, 160, 120]], paragraphs=[])
    packet = None

    def tick(n, body, *, incoming=False):
        nonlocal packet
        rows = [dict(text=header, box=[4, 4, 100, 19]), dict(text=body, box=[4, 32, 153, 55])]
        if fault == "extra":
            rows.append(dict(text="Wait", box=[5, 60, 64, 83]))
        if fault == "competing":
            rows.append(dict(text=capture, box=[3, 67, 156, 90]))
        sample = SimpleNamespace(stream="local", epoch=2, seq=n - 1, ms=(n - 1) * 100)
        if incoming and (fault != "duplicate" or n != 6):
            packet = sample
            edits.submit_text(sample, rows, len(rows) - (fault == "incomplete"))
        seq = packet.seq if packet and not (fault == "delivery_lag" and incoming) else 0
        st = dict(seq=n, ms=n * 100, stream="local", epoch=3 if n == 8 and fault == "source" else 2, phase="quiet")
        st["objects"] = [
            dict(row, id=i, status="observed", since=seq, evidence={"text": dict(seq=seq, ms=seq * 100)})
            for i, row in enumerate(rows)
        ]
        layout["paragraphs"] = [dict(row, text_ids=[i], region=0) for i, row in enumerate(rows)]
        with patch.object(steps, "analyze_controls", return_value=layout):
            assert edits.observe(None, st, speech) is None

    speech.update([event(1, "Hands off", 5, 90)])
    tick(1, "Hands off")
    assert edits.paused
    if fault == "lingering":
        tick(3, "Hands off")
    tick(4, capture, incoming=True)
    if fault == "delivery_lag":
        tick(5, capture)
    tick(6, capture, incoming=fault != "single")
    if fault == "delivery_lag":
        tick(7, capture)
    if fault == "gap":
        speech.update([event(2, "", 620, 631, "gap")])
    if fault == "revoke":
        tick(7, "Hands off")
    speech.update(
        [
            event(
                3,
                text,
                545 if fault == "earlier" else 20 if fault == "stale" else 210,
                760,
                "partial" if fault == "partial" else "final",
            )
        ]
    )
    tick(85 if fault == "late" else 8, "Enable notes")
    assert edits.paused is (fault not in ("ok", "no_comma", "lingering", "delivery_lag"))
    if fault == "ok":
        assert edits.pending is None and edits.successor is None and not edits.sent
        assert 1 in edits.done


@pytest.mark.parametrize("old,new,same", [
    ("Your turn —", "Your turn -", True),
    ("You may resume–", "You may resume —", True),
    ("Wait —", "Wait -", False),
    ("Do not resume —", "Do not resume -", False),
    ("Your turn —", "Your turn?", False),
    ("New price —", "New price -", False),
])
def test_line_ending_return_dash_only_unifies_equivalent_clauses(old, new, same):
    def reading(i, line, status="observed", x=20):
        return dict(
            id=i, status=status, text=line, box=[x, 30, x + 170, 60], since=i,
            evidence=dict(text=dict(seq=i, ms=100 * i)),
        )

    def visible(*objects):
        return steps.edit_view(dict(seq=5, ms=500, objects=list(objects)))["objects"]

    first, second = reading(1, old), reading(2, new)
    assert visible(first, second) == ([second] if same else [first, second])
    assert len(visible(reading(1, old, "tracked"), second)) == 2
    assert len(visible(first, reading(2, new, x=230))) == 2
    assert len(visible(first, reading(1, new))) == 2
