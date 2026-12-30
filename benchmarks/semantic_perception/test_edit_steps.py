from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import edit_steps as steps
    from .speech_context import SpeechContext
else:
    import edit_steps as steps
    from speech_context import SpeechContext


def layout():
    return dict(
        controls=[
            dict(id=15, group=1, selected=False, text="Wide", score=0.9, box=[0, 1, 30, 60]),
            dict(id=18, group=1, selected=True, text="Compact", score=0.9, box=[30, 1, 60, 60]),
            dict(id=20, group=None, selected=None, text="Apply now", score=0.9, box=[1, 80, 100, 120]),
        ],
        paragraphs=[dict(text="Make the layout wide")],
    )


def test_edit_view_removes_only_old_ocr_duplicates_of_current_readings():
    def row(i, text="3/7", x=55, seq=7, status="observed"):
        return dict(
            id=i,
            text=text,
            box=[x, 32, x + 60, 55],
            status=status,
            since=seq,
            evidence={"text": dict(seq=seq, ms=100 * seq)},
        )

    new = row(9, seq=14)
    frame = dict(seq=16, ms=1600, objects=[row(1, x=53), new, row(5, text="More", x=140)])
    assert steps.edit_view(frame)["objects"] == [new, frame["objects"][2]]
    assert len(frame["objects"]) == 3
    for other in (
        row(2, text="4/7"),
        row(2, x=88),
        row(2, seq=14),
        row(2, status="tracked"),
        row(2, seq=19),
        dict(row(2), evidence={}),
        dict(row(2), evidence={"visual": {}}),
    ):
        current = dict(frame, objects=[new, other])
        assert steps.edit_view(current)["objects"] == [new, other]
    ancient = dict(frame, ms=9200)
    assert steps.edit_view(ancient)["objects"] == frame["objects"]
    fresh_track = row(12, seq=15, status="tracked")
    observed = [frame["objects"][0], fresh_track]
    assert steps.edit_view(dict(frame, objects=observed))["objects"] == [fresh_track]
    for old in (
        row(2, status="tracked"),
        row(2, seq=15),
        row(2, x=76),
        row(2, text="3/8"),
    ):
        pair = [old, fresh_track]
        assert steps.edit_view(dict(frame, objects=pair))["objects"] == pair


@pytest.mark.parametrize("fault", ["none", "stale", "multiple", "displaced", "extra", "different", "other_box"])
def test_line_and_parent_do_not_join_a_heading_to_the_body(fault):
    from freefall.perception.controls import _captions, _paragraphs

    def line(i, text, box):
        return dict(id=i, text=text, box=box, since=1, status="observed", evidence={"text": dict(seq=11, ms=700)})

    title = line(8, "Author", [87, 54, 163, 80])
    outer = line(9, "Author", [22, 40, 160, 93])
    outer.update(status="tracked", text_rows=[dict(text=title["text"], box=title["box"], confidence=0.95)])
    outer["evidence"]["moving_text"] = dict(seq=11, ms=700)
    body = [line(10, "Make the", [20, 114, 154, 150]), line(11, "layout wide", [20, 152, 181, 189])]
    state = dict(seq=14, ms=913, objects=[outer, title, *body])
    if fault == "stale":
        outer["evidence"]["moving_text"]["seq"] = 6
    if fault == "multiple":
        state["objects"].append(dict(title, id=14))
    if fault == "displaced":
        outer["text_rows"][0]["box"] = [27, 55, 106, 81]
    if fault == "extra":
        outer["text_rows"].append(dict(text="No", box=[28, 56, 63, 78]))
    if fault == "different":
        outer["text"] = "Avoid"
    if fault == "other_box":
        outer["box"] = [212, 37, 372, 93]

    def lines(objects):
        return [p["text"] for p in _paragraphs(_captions(objects), [[2, 5, 402, 211]])]

    observed = steps.edit_view(state)["objects"]
    assert outer["text"] and len(observed) == len(state["objects"])
    if fault == "none":
        assert "Make the layout wide" not in lines(state["objects"])
        assert sorted(lines(observed)) == ["Author", "Make the layout wide"]
        assert observed[0]["id"] == outer["id"] and not observed[0]["text"]
    else:
        assert observed == state["objects"]


@pytest.mark.parametrize("fault", ["none", "missing", "order", "reused", "older"])
def test_projected_paragraph_requires_every_direct_line_once(fault):
    stamp = dict(seq=7, ms=730)
    rows = [dict(text="Click the", box=[10, 12, 130, 42]), dict(text="wide option", box=[9, 47, 149, 76])]
    lines = [dict(**row, id=i, status="observed", evidence=dict(text=stamp)) for i, row in enumerate(rows)]
    parent = dict(
        id=19,
        box=[6, 8, 152, 80],
        status="tracked",
        text="Click the wide option",
        text_rows=rows,
        evidence=dict(text=stamp, moving_text=stamp),
    )
    if fault == "missing":
        lines.pop()
    if fault == "order":
        rows.reverse()
    if fault == "reused":
        lines[1]["id"] = lines[0]["id"]
    if fault == "older":
        lines[1]["evidence"] = dict(text=dict(seq=6, ms=620))
    state = dict(seq=9, ms=950, objects=[parent, *lines])
    copy = steps.edit_view(state)
    assert bool(copy["objects"][0]["text"]) == (fault != "none")
    assert parent["text"] and copy["objects"][1:] == lines


def test_scope_extraction():
    assert not steps.extract("Do not click Apply after each change.")
    assert not steps.extract("Click Apply after the talk.")
    assert steps.extract("Click Apply now after each edit. Tap Close at the end.") == dict(
        confirm="Apply now", finish="Close"
    )


def test_utterance_requires_caption_and_selection():
    q = SimpleNamespace(id=55, final=True, text="Make the layout wide")
    p = dict(confirm="Apply now")
    d = layout()
    assert steps.propose(d, p, q)["target"] == 15
    d["controls"][0]["selected"] = True
    d["controls"][1]["selected"] = False
    assert steps.propose(d, p, q)["target"] == 20
    d["controls"][0]["selected"] = None
    assert not steps.propose(d, p, q)
    d = layout()
    d["paragraphs"][0]["text"] = "Change the layout to compact"
    assert not steps.propose(d, p, q)
    q.text = "Do not make the layout wide"
    assert not steps.propose(layout(), p, q)


def test_change_readback_before_confirmation():
    q = SimpleNamespace(id=55, final=True, text="Make the layout wide", end_ms=20)
    v = SimpleNamespace(ready=True, sentences=[q])
    e = steps.Edits(dict(confirm="Apply now"), lambda **kw: None)

    def tick(seq):
        return e.observe(None, dict(seq=seq, ms=seq * 100, objects=[], phase="quiet"), v)

    d = layout()
    with patch.object(steps, "analyze_controls", return_value=d):
        assert not tick(1)
        action = tick(2)
        assert action["action"] == "choose"
        e.receipt(action)
        assert not tick(3)
        d["controls"][0]["selected"] = True
        d["controls"][1]["selected"] = False
        assert not tick(4)
        v.ready = False
        assert not tick(5)
        v.ready = True
        assert not tick(6)
        confirmed = tick(7)
        assert confirmed["action"] == "confirm"
        e.receipt(confirmed)
        assert not tick(8)
        assert not tick(9)


def test_pause_blocks_old_request_after_handback():
    voice = SimpleNamespace(
        ready=True, sentences=[SimpleNamespace(id=1, text="Make the layout wide", final=True, end_ms=10)]
    )
    edits = steps.Edits(dict(confirm="Apply now"), lambda **k: None)

    def tick(seq, caption=""):
        return edits.observe(None, dict(seq=seq, ms=seq * 100, objects=[dict(text=caption)], phase="quiet"), voice)

    with patch.object(steps, "analyze_controls", return_value=layout()):
        assert not tick(1, "Hands off")
        assert not tick(2) and edits.paused
        assert not tick(3, "Your turn") and not edits.paused
        assert not tick(4)
        voice.sentences[0].id = 2
        assert not tick(5)
        assert tick(6)["action"] == "choose"


def test_text_translation_offers_only_a_unique_proven_caption():
    request = "Move the heading to the bottom"
    utterance = SimpleNamespace(id=1, text=request, final=True, end_ms=10)
    plan = dict(confirm="Apply now", placement={"objects": [dict(name="heading", style="text")]})
    item = dict(id=39, box=[40, 26, 90, 42], draggable=True, text_like=True, text="Nova", text_ids=[39])
    area = dict(reason="observed", box=[0, 0, 120, 100], ambiguous=False, elements=[item])
    view = layout()
    view["paragraphs"] = [dict(text=request)]
    with patch.object(steps, "analyze_workarea", return_value=area):
        offer = steps.placement_proposal(view, plan, utterance, None, {})
        assert offer["binding"]["caption"] == "Nova"
        item["text_ids"].append(40)
        assert not steps.placement_proposal(view, plan, utterance, None, {})
    edits = steps.Edits(plan, lambda **kw: None)
    edits.pending = offer
    same_id = dict(offer, action="confirm")
    assert not edits._readback(same_id)
    other = dict(offer, action="confirm", binding=dict(offer["binding"], id=40))
    assert not edits._readback(other)


@pytest.mark.parametrize("fault", ["ok", "old_instruction", "different_request", "unreceipted", "takeover"])
def test_while_listening_only_read_back_a_sent_caption_never_issue_a_confirmation(fault):
    request = "Move the heading to the bottom"
    plan = dict(confirm="Apply now", placement={"objects": [dict(name="heading", style="text")]})
    sent = dict(
        uid=1, request=request, action="place", option="Move heading",
        binding=dict(kind="placement", id=31, caption="Nova"),
    )
    edits = steps.Edits(plan, lambda **kw: None)
    calls = []
    edits.preview = SimpleNamespace(reacquired=lambda image, state, new: calls.append(new["id"]) or True)
    if fault != "unreceipted":
        edits.receipt(sent)
    previous = SimpleNamespace(id=8 if fault == "old_instruction" else 1, text=request, final=True, end_ms=10)
    pending = SimpleNamespace(id=9, final=False, text="Someone", end_ms=43)
    voice = SimpleNamespace(ready=False, sentences=[previous, pending])
    new = dict(sent, action="confirm", binding=dict(sent["binding"], id=32))
    if fault == "different_request":
        new["request"] = "Move the heading to the top"
    state = dict(seq=2, ms=60, objects=[dict(text="My turn")] if fault == "takeover" else [], phase="quiet")
    with patch.object(steps, "analyze_controls", return_value=layout()), patch.object(
        steps, "placement_proposal", return_value=new
    ):
        assert edits.observe(None, state, voice) is None and edits.previous is None
        assert not edits.confirmed and not edits.done.intersection({1})
    assert calls == ([32] if fault == "ok" else [])


def test_only_confirm_a_visibly_placed_element():
    request = "Move the emblem to the upper left"
    voice = SimpleNamespace(ready=True, sentences=[SimpleNamespace(id=1, text=request, final=True, end_ms=10)])
    edits = steps.Edits(
        dict(confirm="Apply now", placement={"objects": [dict(name="emblem", style="graphic")]}), lambda **k: None
    )
    element = dict(id=37, box=[45, 40, 65, 60], draggable=True, text_like=False, text="")
    area = dict(reason="observed", box=[0, 0, 120, 100], ambiguous=False, elements=[element])
    d = layout()
    d["paragraphs"] = [dict(text=request)]

    def tick(seq):
        return edits.observe(None, dict(seq=seq, ms=seq * 100, objects=[], phase="quiet"), voice)

    with (
        patch.object(steps, "analyze_controls", return_value=d),
        patch.object(steps, "analyze_workarea", return_value=area),
    ):
        assert not tick(1)
        action = tick(2)
        assert action["action"] == "place"
        edits.receipt(action)
        assert not tick(3)
        assert not tick(4)
        x, y = action["points"][1]
        element["box"] = [x - 10, y - 10, x + 10, y + 10]
        assert not tick(5)
        assert tick(6)["action"] == "confirm"


def session():
    events = []
    edits = steps.Edits(dict(confirm="Apply now", finish="Close"), lambda **event: events.append(event))
    voice = SimpleNamespace(
        ready=True, sentences=[SimpleNamespace(id=7, final=True, text="Make the layout wide", end_ms=1)]
    )
    d = layout()

    def tick(n, *lines, epoch=1):
        state = dict(seq=n, epoch=epoch, ms=n * 100, objects=[dict(text=t) for t in lines], phase="quiet")
        with patch.object(steps, "analyze_controls", return_value=d):
            return edits.observe(None, state, voice)

    return edits, d, voice, events, tick


def test_handback_must_be_new_affirmative_and_start_fresh():
    edits, _, voice, _, tick = session()
    assert not tick(1, "Your turn")
    first = tick(2, "Your turn")
    assert not tick(3, "Your turn", "Hands off")
    assert not tick(4, "Your turn") and edits.paused
    assert not tick(5, "Not your turn") and edits.paused
    assert not tick(6, "Your", "turn") and edits.paused
    voice.ready = False
    assert not tick(7, "Back to you") and edits.paused
    voice.ready = True
    assert not tick(8, "Back to you") and not edits.paused
    assert not tick(9) and not tick(10)
    voice.sentences[0].id = 8
    assert not tick(11)
    assert tick(12)["revision"] > first["revision"]


def test_confirmation_requires_same_site_and_consistent_single_selection():
    edits, d, _, events, tick = session()
    assert not tick(1)
    edits.receipt(tick(2))
    d["controls"][0]["selected"] = True
    assert not tick(3) and not tick(4)
    d["controls"][1]["selected"] = False
    d["controls"][0]["box"] = [95, 1, 125, 60]
    assert not tick(5) and not tick(6)
    assert events[-1]["reason"] == "await_readback"
    d["controls"][0].update(id=42, box=[0, 1, 30, 60])
    assert not tick(7)
    assert tick(8)["action"] == "confirm"


def test_no_replay_after_source_change_or_change_of_mind():
    edits, d, voice, _, tick = session()
    assert not tick(1)
    sent = tick(2)
    edits.receipt(sent)
    voice.sentences[0] = SimpleNamespace(id=8, text="Actually, make the layout compact", final=True, end_ms=240)
    assert not tick(3) and not tick(4)
    d["paragraphs"][0]["text"] = "Make the layout compact"
    assert not tick(5)
    updated = tick(6)
    assert updated["action"] == "confirm" and updated["option"] == "Compact"
    assert updated["revision"] != sent["revision"]
    assert not tick(7, epoch=2) and not tick(8, epoch=2) and not tick(9, epoch=2)


def test_a_loose_completion_caption_while_the_old_request_remains_cannot_finish():
    edits, d, _, _, tick = session()
    d["controls"][0]["selected"], d["controls"][1]["selected"] = True, False
    assert not tick(1)
    edits.receipt(tick(2))
    d["controls"].append(dict(d["controls"][2], id=88, text="Close"))
    assert not tick(3, "All done") and not tick(4, "All done")
    d["controls"].pop(2)
    assert not tick(5, "Not all done") and not tick(6, "Not all done")
    assert not tick(7, "All done") and not tick(8, "All done")


def endpoint(uid, text, ms):
    return dict(kind="final", utterance_id=uid, text=text, revision=1, end_ms=ms)


def test_empty_final_never_authorizes_a_previous_unsent_request_or_finish():
    voice = SpeechContext()
    edits, d, _, _, _ = session()
    request = d["paragraphs"][0]["text"]
    voice.update([endpoint(1, request, 25), endpoint(2, "", 75)])

    def tick(n):
        with patch.object(steps, "analyze_controls", return_value=d):
            return edits.observe(None, dict(seq=n, ms=n * 100, objects=[dict(text="All done")], phase="quiet"), voice)

    assert not tick(1) and not tick(2)
    voice.update([endpoint(3, request, 250)])
    assert not tick(3) and tick(4)["action"] == "choose"
    d["controls"][0]["selected"], d["controls"][1]["selected"] = True, False
    assert not tick(5)
    edits.receipt(tick(6))
    d["controls"][2].update(id=33, text="Close")
    voice.update([endpoint(4, "", 650)])
    assert not tick(7) and not tick(8)


@pytest.mark.parametrize(
    "fault",
    (
        "none",
        "incomplete",
        "stale",
        "mixed",
        "unbound",
        "moved",
        "conflict",
        "foreign",
        "not_selected",
        "second",
        "identical_refresh",
        "changed_refresh",
        "expired",
        "stale_option",
    ),
)
def test_empty_final_requires_current_in_place_readback_and_does_not_block_a_new_request(fault):
    edits, d, _, _, _ = session()
    voice = SpeechContext()
    spoken = d["paragraphs"][0]["text"]
    voice.update([endpoint(1, spoken, 25)])
    d["regions"] = [[100, 0, 300, 100]]
    d["paragraphs"][0].update(text_ids=[40, 41], box=[105, 5, 245, 50], region=0)
    for control in d["controls"]:
        control["text_ids"] = [control["id"]]
    rows = [
        dict(text="Make the", box=[105, 5, 200, 25]),
        dict(text="layout wide", box=[105, 30, 245, 50]),
        *[dict(text=c["text"], box=c["box"]) for c in d["controls"]],
    ]
    sample = SimpleNamespace(stream="capture", epoch=1, seq=4, ms=400)
    accepted = len(rows)

    def tick(n):
        objects = [
            dict(id=i, status="observed", since=1, evidence={"text": dict(seq=sample.seq, ms=sample.ms)}, **r)
            for i, r in zip([40, 41, 15, 18, 20], rows)
        ]
        if fault in ("mixed", "stale_option"):
            objects[1 if fault == "mixed" else 2]["evidence"]["text"] = dict(seq=2, ms=200)
        if fault == "unbound":
            objects.pop(0)
        state = dict(seq=n, ms=n * 100, objects=objects, stream="capture", epoch=1, phase="quiet")
        if fault == "expired" and n in (5, 6, 7):
            state["ms"] += 1500
        with patch.object(steps, "analyze_controls", return_value=d):
            return edits.observe(None, state, voice)

    assert not tick(1)
    edits.receipt(tick(2))
    voice.update([endpoint(2, "", 290)])
    assert not tick(3)
    if fault != "not_selected":
        d["controls"][0]["selected"], d["controls"][1]["selected"] = True, False
    if fault == "incomplete":
        accepted -= 1
    if fault == "stale":
        sample.seq, sample.ms = 2, 200
    if fault == "moved":
        d["controls"][0]["box"] = [50, 80, 80, 140]
    if fault == "foreign":
        sample.stream = "other"
    if fault == "conflict":
        rows.append(dict(text="Do not", box=[105, 55, 168, 75]))
        accepted += 1
    edits.submit_text(sample, rows, accepted)
    assert not tick(5)
    if fault == "second":
        voice.update([endpoint(3, "", 510)])
    if fault in ("identical_refresh", "changed_refresh"):
        # Newly received OCR has not entered the current frame's state yet.
        refresh = [dict(r) for r in rows]
        if fault == "changed_refresh":
            refresh[1]["text"] = "layout compact"
        edits.submit_text(SimpleNamespace(stream="capture", epoch=1, seq=5, ms=500), refresh, accepted)
    result = tick(6)
    if fault in ("none", "identical_refresh"):
        assert result["action"] == "confirm" and result["uid"] == 1
        edits.receipt(result)
    else:
        assert not result
    assert not tick(7)
    voice.update([endpoint(4, "Make the layout compact", 710)])
    d["paragraphs"][0]["text"] = "Make the layout compact"
    assert not tick(8) and tick(9)["uid"] == 4
