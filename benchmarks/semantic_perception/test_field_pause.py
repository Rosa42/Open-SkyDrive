"""No external inference. Exercise the edit ledger through interrupted observations."""

from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

if __package__:
    from . import field_transfer as tx
else:
    import field_transfer as tx


def panel(seq, stamp, **changes):
    names = [["", "Area", "Rate"], ["Oak", "", "12"], ["Ash", "", "17"]]
    names[1][2] = changes.get("value", "12")
    names[2][0] = changes.get("label", "Ash")
    shift = changes.get("shift", 0)
    step = 36
    cells, objects = [], []
    for row, line in enumerate(names):
        for col, text in enumerate(line):
            l, t = col * step + shift, row * step
            rect = [l, t, l + step, t + step]
            header = not row or not col
            ids = []
            if text:
                ids = [len(objects) + 1]
                when = stamp - 1 if changes.get("mixed") and row == 1 and col == 2 else stamp
                objects.append(
                    dict(
                        id=ids[0],
                        box=rect,
                        status="observed",
                        text=text,
                        since=1,
                        evidence={"text": dict(seq=when, ms=when * 200)},
                    )
                )
            cells.append(
                dict(
                    row=row,
                    col=col,
                    header=header,
                    text=text,
                    text_ids=ids,
                    box=rect,
                    center=[l + step // 2, t + step // 2],
                    ambiguous=False,
                    ink=bool(text),
                    entry=not header and not text,
                    row_label=line[0],
                    column_label=names[0][col],
                    row_labels=[line[0]],
                    column_labels=[names[0][col]],
                )
            )
    grid = dict(
        reason="observed",
        ambiguous=False,
        header_rows=[0],
        header_cols=[0],
        box=[shift, 0, shift + 3 * step, 3 * step],
        rows=3,
        cols=3,
        cells=cells,
    )
    return (dict(reason="no_grid"), []) if changes.get("missing") else (grid, objects)


class Study:
    def __init__(self):
        self.image = np.zeros((140, 130, 3), dtype=np.uint8)
        self.image[4:10, 3:8] = 80
        self.voice = SimpleNamespace(discontinuities=0, ready=True, sentences=[])
        self.logs = []
        self.form = tx.Transfer("", dict(finish=None, sums=False), lambda **x: self.logs.append(x))
        self.workers = None
        self.tick(1)
        self.form._update(
            dict(assign=[dict(row_label="Oak", column_label="Rate", value="25")]),
            SimpleNamespace(text="Change Oak rate to 25", id=5),
            *self.form.fingerprint,
        )
        self.tick(2)
        self.before = self.form.version

    def tick(self, seq, *, stamp=None, epoch=1, reset=None, stream="screen", ms=None, **kw):
        grid, objects = panel(seq, stamp or seq, **kw)
        state = dict(
            seq=seq,
            ms=ms if ms is not None else seq * 200,
            epoch=epoch,
            reset=reset,
            stream=stream,
            phase="baseline" if reset else "quiet",
            width=130,
            height=140,
            objects=objects,
        )
        with patch.object(tx, "analyze_table", return_value=grid):
            return self.form.observe(self.image, state, self.voice, self.workers)

    def interrupt(self):
        for seq in range(3, 8):
            assert self.tick(seq, missing=True) is None


@pytest.mark.parametrize("reason", ["cancel", "timeout", "ranked", "unsupported_sum"])
def test_failed_correction_withdraws_old_assignments_even_after_stable_evidence(reason):
    s = Study()
    assert s.tick(3)["value"] == "25"
    voice = SimpleNamespace(text="Cancel the previous change", id=6)
    if reason == "timeout":

        def fail():
            raise TimeoutError

        rows, columns = s.form.fingerprint
        s.form.pending = SimpleNamespace(done=lambda: True, result=fail), voice, rows, columns, rows
    else:
        result = {"cancel": None, "ranked": dict(ranked=dict(column="missing")), "unsupported_sum": dict(sum=["Rate"])}
        s.form._update(result[reason], voice, *s.form.fingerprint)
    assert s.tick(4) is None and s.tick(5) is None
    assert s.form.version > s.before and not s.form.targets and s.form.unresolved
    s.form._update(
        dict(assign=[dict(row_label="Ash", column_label="Rate", value="30")]),
        SimpleNamespace(text="Make Ash rate 30", id=7),
        *s.form.fingerprint,
    )
    assert s.tick(6) is None
    assert s.tick(7)["value"] == "30"
    assert set(s.form.targets) == {("Ash", "Rate")}


def test_resume_requires_independent_new_samples_then_fresh_stable_proposal():
    s = Study()
    s.interrupt()
    assert s.form.version > s.before and s.form.previous is None
    assert not s.tick(8, stamp=7)
    assert not s.tick(9, stamp=7)
    assert not s.tick(10, stamp=9)
    assert not s.tick(11)
    assert s.tick(12)["value"] == "25"


def test_isolated_short_visual_gap_does_not_carry_an_old_decision():
    s = Study()
    assert not s.tick(3, ms=690, reset="time_gap", epoch=2, missing=True)
    assert not s.tick(4, epoch=2, stamp=4)
    assert not s.tick(5, epoch=2, stamp=5)
    assert not s.tick(6, epoch=2)
    assert s.tick(7, epoch=2)["value"] == "25" and s.form.version > s.before


@pytest.mark.parametrize("fault", ["none", "pixels", "speech", "label", "old"])
def test_short_gap_immediately_after_write_readback(fault):
    s = Study()
    s.form._update(
        dict(assign=[dict(row_label="Ash", column_label="Rate", value="31")]),
        SimpleNamespace(text="Change Ash rate to 31", id=4),
        *s.form.fingerprint,
    )
    offer = s.tick(3)
    assert offer["value"] == "25"
    s.form.receipt(offer)
    assert not s.tick(4, ms=890, reset="time_gap", epoch=2, missing=True)
    assert not s.tick(5, value="25", epoch=2)
    assert not s.tick(6, value="25", epoch=2)
    assert offer["token"] in s.form.verified
    previous = s.form.version
    if fault == "pixels":
        s.image[30, 32] += 1
    if fault == "speech":
        s.voice.discontinuities += 1
    assert not s.tick(7, ms=1490, reset="time_gap", epoch=3, missing=True)
    assert not s.form.preview and not s.form.previous
    assert s.form.version > previous
    assert not s.tick(8, value="25", label="Aspen" if fault == "label" else "Ash", epoch=3)
    assert not s.tick(9, value="25", stamp=6 if fault == "old" else 9, epoch=3)
    assert not s.tick(10, value="25", epoch=3)
    next_offer = s.tick(11, value="25", epoch=3)
    if fault == "none":
        assert next_offer and next_offer["value"] == "31"
        assert s.form.sent == s.form.verified == {offer["token"]}
    else:
        assert not next_offer


@pytest.mark.parametrize("fault", ["repeated", "excess", "not_time", "lost_frame"])
def test_only_one_short_clock_reset_may_be_bridged(fault):
    s = Study()
    seq = 4 if fault == "lost_frame" else 3
    ms = 1100 if fault == "excess" else 690
    reset = "resize" if fault == "not_time" else "time_gap"
    assert not s.tick(seq, ms=ms, reset=reset, epoch=2, missing=True)
    if fault == "repeated":
        assert not s.tick(4, ms=1000, reset="time_gap", epoch=3, missing=True)
    assert not s.form.targets


@pytest.mark.parametrize("fault", ["pixels", "label", "value", "position", "stream", "audio", "expired", "epoch"])
def test_no_return_to_an_old_table_after_conflict_or_expiry(fault):
    s = Study()
    s.interrupt()
    kw = {
        "label": dict(label="Alder"),
        "value": dict(value="55"),
        "position": dict(shift=2),
        "stream": dict(stream="new"),
        "epoch": dict(epoch=2),
        "expired": dict(ms=5000),
    }.get(fault, {})
    if fault == "pixels":
        s.image[20, 20] += 1
    if fault == "audio":
        s.voice.discontinuities += 1
    assert not s.tick(8, **kw)
    s.image[20, 20] = 0
    assert not s.form.targets
    assert all(not s.tick(n) for n in range(9, 15))


@pytest.mark.parametrize("fault", ["unverified", "committed", "unresolved", "overflow"])
def test_never_resume_uncertain_input_or_finished_work(fault):
    s = Study()
    if fault == "unverified":
        s.form.sent.add(("assign", "Oak", "Rate", "25", 5))
    else:
        setattr(s.form, fault, True)
    s.interrupt()
    assert not s.form.targets


@pytest.mark.parametrize("intervening", ["unchanged", "incomplete", "new_stale", "mixed", "expired"])
def test_aging_of_an_existing_receipt_cannot_create_or_replace_a_read(intervening):
    s = Study()
    s.interrupt()
    assert not s.tick(8, stamp=3)
    assert s.form.paused_panel.first == (3, 600)
    assert not s.tick(9, stamp=3)
    # The worker has not yet delivered a second publication. Only the exact
    # receipt previously checked while fresh may remain as historical proof.
    kw = {
        "unchanged": dict(stamp=3),
        "expired": dict(stamp=3),
        "incomplete": dict(missing=True),
        "new_stale": dict(stamp=4, ms=2010),
        "mixed": dict(stamp=4, mixed=True),
    }[intervening]
    assert not s.tick(10, **kw)
    same = intervening in ("unchanged", "expired")
    assert s.form.paused_panel.first == ((3, 600) if same else None)
    if intervening == "expired":
        assert not s.tick(11, ms=2801)
        assert not s.form.targets
        return
    assert not s.tick(11, stamp=9)
    assert (s.form.paused_panel is None) == same
    if same:
        assert not s.tick(12)
        assert s.tick(13)["kind"] == "assign"


def test_stale_and_mixed_readings_do_not_verify_a_table():
    s = Study()
    s.interrupt()
    assert not s.tick(8, stamp=2)
    assert not s.tick(9, mixed=True)
    assert not s.tick(10, mixed=True)
    assert not s.tick(11, stamp=10)
    assert not s.tick(12, stamp=10)
    assert not s.tick(13, stamp=12)
    assert not s.tick(14)
    assert s.tick(15)["kind"] == "assign"


@pytest.mark.parametrize("fault", ["none", "different_grid", "header", "conflict", "pixels", "second"])
def test_single_unclassified_fragment_cannot_supply_a_read_or_contradict_the_register(fault):
    s = Study()
    s.interrupt()
    piece = dict(
        reason="observed" if fault == "different_grid" else "unclassified",
        ambiguous=False,
        partial=True,
        box=[0, 0, 120, 60],
        body_box=None,
        header_rows=[0] if fault == "header" else [],
        header_cols=[],
        cells=[dict(text="15" if fault == "conflict" else "", box=[72, 36, 108, 72])],
    )
    if fault == "pixels":
        s.image[13, 15] += 1
    with patch.object(tx, "analyze_table", return_value=piece):
        for seq in [8, 9] if fault == "second" else [8]:
            state = dict(
                seq=seq,
                ms=seq * 200,
                stream="screen",
                epoch=1,
                reset=None,
                phase="quiet",
                height=140,
                width=130,
                objects=[],
            )
            assert s.form.observe(s.image, state, s.voice, None) is None
    if fault == "none":
        assert s.form.paused_panel and not s.form.paused_panel.first
        assert not s.tick(9) and not s.tick(10) and not s.tick(11)
        assert s.tick(12)["value"] == "25"
    else:
        assert not s.form.targets


@pytest.mark.parametrize("fault", ["none", "missing", "rewritten", "old", "duplicate", "epoch", "moved"])
def test_same_tick_panel_view_is_detached_and_covers_every_in_panel_reading(fault):
    s = Study()
    s.interrupt()
    sample = SimpleNamespace(stream="screen", epoch=1, seq=8, ms=1600)
    state = dict(stream="screen", epoch=1, seq=9, ms=1800, objects=[])
    _, accepted = panel(8, 8)
    rows = [dict(text=o["text"], box=o["box"]) for o in accepted]
    rows.append(dict(text="unrelated", box=[2, 118, 77, 138]))
    if fault == "missing":
        accepted.pop()
    elif fault == "rewritten":
        accepted[1]["text"] = "Area"
    elif fault == "old":
        accepted[0]["evidence"]["text"]["seq"] = 7
    elif fault == "duplicate":
        rows.append(rows[1])
    elif fault == "epoch":
        sample.epoch = 0
    elif fault == "moved":
        accepted[-1]["box"] = accepted[0]["box"]
    view = s.form.paused_panel.delivery(state, sample, accepted, rows)
    assert not state["objects"] and not s.form.paused_panel.first
    if fault == "none":
        assert view and view["objects"] == accepted
    else:
        assert view is None


@pytest.mark.parametrize("invalid", [False, True])
def test_reparse_unresolved_speech_in_order_without_reusing_old_future(invalid):
    s = Study()
    old = SimpleNamespace(id=6, text="Change Oak rate to 17", final=True, end_ms=350)
    new = SimpleNamespace(id=7, text="Change Oak rate to 29", final=True, end_ms=1050)
    s.form.pending = (object(), old, *s.form.fingerprint, [])
    s.form.handled.add(old.id)
    s.voice.sentences = [new]
    s.interrupt()
    assert not s.form.pending
    seen = []

    def submit(fn, prompt, text, rows, columns):
        seen.append(text)
        answer = dict(assign=[dict(row_label="Oak", column_label="Rate", value=text.split()[-1])])
        if invalid and text == new.text:
            answer = None
        return SimpleNamespace(done=lambda: True, result=lambda: answer)

    s.workers = SimpleNamespace(submit=submit)
    assert not s.tick(8) and not s.tick(9)
    assert not seen
    assert not s.tick(10) and not s.tick(11) and not s.tick(12)
    assert seen == [old.text, new.text]
    if invalid:
        assert not s.tick(13) and not s.tick(14) and not s.form.targets
    else:
        assert s.tick(13)["value"] == "29"


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "wrong",
        "outside",
        "conflict",
        "weak",
        "moved",
        "other",
        "stale",
        "duplicate",
        "edge",
        "padded",
        "offset",
        "tall",
        "bleed",
        "rival",
    ],
)
def test_one_returning_index_does_not_change_the_identity_of_a_frozen_panel(fault):
    fp = tx.field_pause
    image = np.zeros((100, 160, 3), np.uint8)
    voice = SimpleNamespace(discontinuities=0)
    fields_key = (("Oak", "Ash"), ("Width", "Depth", "Height"))
    letter = 0 if fault == "edge" else 1

    def view(n, recovery=False):
        labels = ["B", "C", "D"]
        if not recovery:
            labels[letter] = ""
        elif fault == "wrong":
            labels[letter] = "K"
        rows = [["", *labels], ["Type", *fields_key[1]], ["Oak", "3", "", ""], ["Ash", "", "", "5"]]
        if fault == "other" and recovery:
            rows[2][1] = "4"
        cells, objects = [], []
        for r, values in enumerate(rows):
            for c, text in enumerate(values):
                header = r < 2 or c == 0
                extra = r == 0 and c == letter + 1
                box = [40 * c, 24 * r, 40 * c + 40, 24 * r + 24]
                ids = []
                if text:
                    ids = [len(objects) + 1]
                    stamp = n - 2 if extra and fault == "stale" else n
                    objects.append(
                        dict(
                            id=ids[0],
                            text=text,
                            status="observed",
                            since=0,
                            box=[0, 0, 40, 24] if extra and fault == "outside" else box,
                            evidence={"text": dict(seq=stamp, ms=stamp * 100)},
                        )
                    )
                    if extra and fault == "duplicate":
                        ids.append(ids[0])
                cells.append(
                    dict(
                        box=box,
                        row=r,
                        col=c,
                        text=text,
                        header=header,
                        ambiguous=extra and fault == "conflict" and recovery,
                        entry=not header and not text,
                        ink=bool(text) or extra and fault != "weak",
                        text_ids=ids,
                        row_labels=[values[0]],
                        row_label=values[0],
                        column_labels=[labels[c - 1], rows[1][c]],
                        column_label=rows[1][c],
                    )
                )
        grid = dict(
            reason="observed", ambiguous=False, box=[0, 0, 160, 96], cells=cells, header_cols=[0], header_rows=[0, 1]
        )
        state = dict(stream="screen", epoch=1, seq=n, ms=n * 100, width=160, height=100, phase="quiet", objects=objects)
        return state, grid, tx.get_fields(grid)

    st, grid, fields = view(2)
    prior = fp.capture(image, st, voice, grid, fields, fields_key)
    assert prior and prior.follows(image, view(3)[0], voice)
    st, grid, fields = view(4)
    assert prior.check(image, st, voice, grid, fields) == "wait"
    if fault == "moved":
        image[3, 7] = 65
    st, grid, fields = view(5, True)
    if fault in ("padded", "offset", "tall", "bleed", "rival"):
        label = next(o for o in st["objects"] if o["text"] == "C")
        label["box"] = [91, 0, 109, 28]
        if fault == "offset":
            label["box"] = [80, 0, 86, 28]
        if fault == "tall":
            label["box"][-1] = 32
        if fault == "bleed":
            label["box"][0] = 79
        if fault == "rival":
            st["objects"].append(dict(label, id=81, text="F"))
    status = prior.check(image, st, voice, grid, fields)
    assert (status == "verified") is (fault in ("none", "padded"))
    assert prior.register[letter + 1][1] == ""
