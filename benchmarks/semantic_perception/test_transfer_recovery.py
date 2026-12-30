from types import SimpleNamespace
from unittest.mock import patch

import pytest

if __package__:
    from . import field_transfer as tx
    from .test_field_transfer import example, field
else:
    import field_transfer as tx
    from test_field_transfer import example, field


def view(seq, *, reset=None, amount="32", stamp=None, stream="one", clock=None, rename=False, changed=False):
    grid = dict(reason="observed", ambiguous=False, header_rows=[0], header_cols=[0], box=[30, 30, 330, 220], cells=[])
    objects = []
    for i, label in enumerate(["Oak", "Pine" if rename else "Elm"]):
        for j, name in enumerate(["Width", "Rate"]):
            cell = field(
                label, name, amount if (i, j) == (0, 1) else ("9" if changed else "50") if j == 1 else "", i + 1
            )
            cell.update(
                col=j + 1,
                center=[110 + j * 100, 80 + i * 50],
                box=[65 + j * 100, 60 + i * 50, 155 + j * 100, 100 + i * 50],
            )
            cell["text_ids"] = []
            if cell["text"]:
                stamp = seq - 1 if stamp is None else stamp
                uid = 100 + i
                cell["text_ids"] = [uid]
                objects.append(
                    dict(
                        id=uid,
                        text=cell["text"],
                        box=cell["box"],
                        status="observed",
                        evidence={"text": {"seq": stamp, "ms": stamp * 100 + 300 * (stamp >= 5)}},
                    )
                )
            grid["cells"].append(cell)
    state = dict(
        stream=stream,
        epoch=1 + int(seq >= 5),
        seq=seq,
        phase="baseline" if reset else "quiet",
        width=460,
        height=270,
        objects=objects,
        ms=clock if clock is not None else 100 * seq + 300 * (seq >= 5),
        reset=reset,
    )
    return state, grid


def start(*, send=True):
    form = example()
    speech = SimpleNamespace(ready=True, sentences=[], discontinuities=0)

    def tick(seq, **kw):
        state, grid = view(seq, **kw)
        with patch.object(tx, "analyze_table", return_value=grid):
            return form.observe(None, state, speech, None)

    tick(1, amount="10")
    tick(2, amount="10")
    for uid, row, value in [(3, "Elm", "90"), (4, "Oak", "32")]:
        form._update(
            dict(assign=[dict(row_label=row, column_label="Rate", value=value)]),
            SimpleNamespace(id=uid, text=f"Set {row} to {value}"),
            ["Oak", "Elm"],
            ["Width", "Rate"],
        )
    tick(3, amount="10")
    action = tick(4, amount="10")
    assert action["row"] == "Oak"
    if send:
        form.receipt(action)
    return form, tick, speech, action


def test_owned_gap_needs_two_new_ocr_packets_and_a_fresh_grant():
    form, tick, speech, action = start()
    version = form.version
    assert not tick(5, reset="time_gap")
    assert not tick(6, stamp=5) and not tick(7, stamp=5) and not tick(8, stamp=5)
    assert action["token"] not in form.verified
    assert not tick(9, stamp=8)
    assert form.version > version and action["token"] in form.verified
    assert not tick(10)
    next_item = tick(11)
    assert next_item["row"] == "Elm" and next_item["value"] == "90"


@pytest.mark.parametrize(
    "fault",
    [
        "rejected",
        "unrelated",
        "resize",
        "missing_frame",
        "stream",
        "late",
        "stale",
        "wrong",
        "changed",
        "rename",
        "audio",
    ],
)
def test_other_breaks_cannot_resurrect_the_old_plan(fault):
    form, tick, speech, action = start(send=fault != "rejected")
    if fault == "unrelated":
        tick(5, amount="10")
        tick(6, reset="time_gap")
    else:
        tick(
            5,
            reset=fault if fault in ("resize", "missing_frame") else "time_gap",
            stream="two" if fault == "stream" else "one",
            clock=8000 if fault == "late" else None,
        )
    if fault == "audio":
        speech.discontinuities += 1
    for seq in range(7, 13):
        assert not tick(
            seq,
            stamp=3 if fault == "stale" else None,
            amount="10" if fault == "wrong" else "32",
            changed=fault == "changed",
            rename=fault == "rename",
        )
    assert action["token"] not in form.verified
    assert not tick(13, clock=8200)
    assert not form.targets


def test_only_observed_whole_status_can_include_a_missing_word_break():
    form = example()
    form.targets["one", "two"] = True
    status = dict(text="Meetingended", box=[30, 4, 130, 22])
    control = dict(text="Submit", box=[12, 24, 77, 44])
    assert form._finish([status, control], 1)
    assert not form._finish([status, control], 0)
    for text in ("Meeting still active", "Meetingending", "Unrelated meeting ended", "Meeting not ended"):
        assert not form._finish([dict(status, text=text), control], 1)


def test_partial_roster_cannot_shrink_a_confirmed_assignment_or_submit():
    form, tick, speech, action = start(send=False)
    complete = form.fingerprint
    for i in range(6, 11):
        state, grid = view(i, amount="10")
        grid["cells"] = grid["cells"][:2]
        with patch.object(tx, "analyze_table", return_value=grid):
            assert not form.observe(None, state, speech, None)
    assert form.fingerprint == complete


def test_old_and_new_text_cannot_supply_one_form_reading():
    state, grid = view(7)
    state["objects"][0]["evidence"]["text"]["seq"] = 3
    assert tx.current_text(state)["objects"] == state["objects"][1:]
    assert len(state["objects"]) == 2


def test_ambiguous_spelling_needs_spoken_alias_and_independent_columns():
    from freefall.perception import aligned_values

    rows, cols = ["lvy", "Ash"], ["Length", "Age"]
    hits = [dict(row_label="lvy", observed_row="Ivy", column_label=c, confidence=0.9) for c in cols]
    with patch.object(aligned_values, "locate", return_value=hits):
        assert tx._spoken_rows("Change Ivy", rows, cols, []) == ["Ivy", "Ash"]
        assert tx._spoken_rows("Change Ash", rows, cols, []) == rows
    with patch.object(aligned_values, "locate", return_value=hits[:1] * 2):
        assert tx._spoken_rows("Change Ivy", rows, cols, []) == rows


def test_deferred_speech_needs_continuous_headers_and_a_complete_grid_to_act():
    from concurrent.futures import Future

    form = example()
    calls = []

    def submit(fn, prompt, text, rows, cols):
        calls.append(text)
        future = Future()
        future.set_result(dict(assign=[dict(row_label="Oak", column_label="Rate", value=text)]))
        return future

    speech = SimpleNamespace(ready=True, sentences=[], discontinuities=0)
    workers = SimpleNamespace(submit=submit)

    def tick(i, *, partial=False, renamed=False):
        state, grid = view(i + 6, amount="10", clock=200 * i)
        for name, rect in [
            ("Oak", [30, 60, 64, 100]),
            ("Elm", [30, 110, 64, 150]),
            ("Width", [65, 30, 155, 59]),
            ("Rate", [165, 30, 255, 59]),
        ]:
            grid["cells"].append(dict(header=True, text=name, box=rect, ambiguous=False))
            state["objects"].append(
                dict(text="Other" if renamed else name, box=rect, status="observed", evidence={"text": {"seq": i + 5}})
            )
        if partial:
            grid = dict(reason="unclassified")
        with patch.object(tx, "analyze_table", return_value=grid):
            return form.observe(None, state, speech, workers)

    for i in range(2):
        assert not tick(i)
    for i in range(2, 12):
        speech.sentences = [SimpleNamespace(id=i, text=str(40 + i), end_ms=200 * i - 10, final=True)]
        assert not tick(i, partial=True)
    assert not calls
    result = None
    for i in range(12, 26):
        result = tick(i)
        if result:
            break
    assert calls == [str(i) for i in range(42, 52)]
    assert result["value"] == "51"
    for i in range(26, 35):
        assert not tick(i, partial=True, renamed=True)
    assert not form.targets and not form.fingerprint
