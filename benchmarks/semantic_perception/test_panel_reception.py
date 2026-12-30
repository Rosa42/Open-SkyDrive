"""Isolated identity-only tests. Nothing can dispatch a command."""

from copy import deepcopy
from types import SimpleNamespace
from unittest.mock import patch

import numpy as np
import pytest

if __package__:
    from . import field_pause, panel_reception
    from . import field_transfer as ft
    from .field_recovery import expectation
else:
    import field_pause
    import field_transfer as ft
    import panel_reception
    from field_recovery import expectation

Reception = panel_reception.Reception


def scene(seq, *, source=None, after=True):
    source = seq if source is None else source
    stamp = dict(seq=source, ms=200 * source)
    state = dict(stream="s", width=80, height=80, seq=seq, ms=200 * seq, epoch=1, reset=None, phase="quiet", objects=[])
    values = [["", "", "I", "J"], ["", "", "K", "L"], ["1", "M", "91" if after else "11", "12"], ["2", "N", "21", "22"]]
    cells = []
    for i, line in enumerate(values):
        for j, value in enumerate(line):
            rect = [20 * j, 20 * i, 20 * j + 20, 20 * i + 20]
            header = i < 2 or j < 2
            ident = i * 4 + j + 1
            cells.append(
                dict(
                    row=i,
                    col=j,
                    box=rect,
                    text=value,
                    header=header,
                    text_ids=[ident] if value else [],
                    ink=bool(value),
                    entry=False,
                    ambiguous=False,
                    row_label=line[1],
                    column_label=values[1][j],
                    row_labels=line[:2],
                    column_labels=[values[k][j] for k in (0, 1)],
                )
            )
            if value:
                state["objects"].append(
                    dict(id=ident, box=rect, status="observed", since=source, text=value, evidence={"text": stamp})
                )
    grid = dict(
        reason="observed",
        ambiguous=False,
        header_cols=[0, 1],
        header_rows=[0, 1],
        box=[0, 0, 80, 80],
        x_edges=list(range(0, 81, 20)),
        y_edges=list(range(0, 81, 20)),
        cells=cells,
        source={k: state[k] for k in ("stream", "seq", "ms", "epoch")},
    )
    return state, grid


class Case:
    method = Reception

    def __init__(self):
        self.speech = SimpleNamespace(discontinuities=0, ready=True, sentences=[])
        state, grid = scene(0, after=False)
        fields = ft.get_fields(grid)
        self.img = np.zeros((80, 80, 3), np.uint8)
        o = self.o = ft.Transfer("", dict(finish=None), lambda **kw: None)
        o.fingerprint = (("M", "N"), ("K", "L"))
        o.anchors = ft._anchors(grid, *o.fingerprint)
        o.panel = field_pause.capture(self.img, state, self.speech, grid, fields, o.fingerprint)
        o.last_grid = state["ms"]
        token = ("assign", "M", "K", "91", 1)
        offer = dict(kind="assign", row="M", column="K", value="91", token=token)
        o.preview = expectation(state, self.speech, fields, offer, grid=grid, image=self.img)
        o.targets["M", "K"] = ("assign", SimpleNamespace(id=1), "91")
        o.requests = 1
        o.receipt(offer)
        self.start_version = o.version
        self.check = self.method.start(o)
        assert self.check
        o.dispatched = None
        self.img[41:59, 41:59] = 123

    def step(self, seq, source=None, bad=None):
        state, grid = scene(seq, source=source)
        rows = state["objects"]
        first = next(i for i, x in enumerate(rows) if x["text"] == "N")
        raw = deepcopy(rows)
        accepted = deepcopy(rows)
        sample = SimpleNamespace(stream="s", epoch=1, seq=source, ms=(source or 0) * 200, image=self.img.copy())
        state["objects"] = rows[:first] + rows[first + 1 :]
        if bad == "missing":
            accepted.pop(first)
        if bad == "conflict":
            raw[first]["text"] = "X"
        if bad == "competing":
            raw.append(deepcopy(raw[first]))
        if bad == "different":
            accepted[first]["box"] = [1, 1, 18, 17]
        if bad == "wrong_batch":
            accepted[first]["evidence"]["text"] = dict(seq=-1, ms=0)
        if bad == "unknown":
            accepted[first]["status"] = "missing"
        if bad == "sample_changed":
            sample.image[36, 37] = 91
        if bad == "source":
            sample.stream = "other"
        if bad == "stamp":
            sample.ms += 10
        if bad == "epoch":
            state["epoch"] += 1
        if bad == "gap":
            state["reset"] = "time_gap"
        if bad == "late":
            state["ms"] += 900
        if bad == "grid":
            grid["x_edges"][1] += 1
        if bad == "changed_value":
            grid["cells"][10]["text"] = "77"
        if bad == "authority":
            self.o.version += 1
        if bad == "retracted":
            self.o.unresolved = True
        if bad == "other":
            self.img[36, 37] = 98
        if source is not None:
            self.check.stage(state, sample, accepted, raw)
        delivery = self.check.take(state)
        with patch.object(panel_reception, "analyze_table", return_value=grid):
            return self.check.step(self.o, self.img, state, self.speech, grid, object(), delivery)


def test_refresh_by_capture_time_only_and_no_verified_value():
    f = Case()
    assert not f.step(1)
    assert f.step(2, 1)
    assert f.o.last_grid == 200 and f.o.version == f.start_version + 1
    assert not f.o.verified and f.o.sent and f.o.targets
    assert f.o.previous is None and f.o.preview is None
    assert not f.step(3, 2, "missing")
    assert f.o.last_grid == 200
    assert not f.step(4)
    assert not f.step(5)
    assert f.step(6, 5)
    assert f.o.last_grid == 1000 and not f.o.verified


@pytest.mark.parametrize(
    "bad",
    [
        "conflict",
        "competing",
        "different",
        "wrong_batch",
        "unknown",
        "sample_changed",
        "source",
        "stamp",
        "epoch",
        "gap",
        "late",
        "grid",
        "changed_value",
        "authority",
        "retracted",
        "other",
        "missing",
    ],
)
def test_no_new_evidence_no_refresh(bad):
    f = Case()
    assert not f.step(1)
    assert not f.step(2, 1, bad)
    assert f.o.last_grid == 0 and not f.o.verified


def test_intermediate_change_cannot_be_erased_by_later_return():
    f = Case()
    assert not f.step(1)
    assert not f.step(2, None, "other")
    f.img[36, 37] = 0
    assert not f.step(3, 1)
    assert f.o.last_grid == 0


def test_old_stamp_and_unobserved_frame_are_not_accepted():
    f = Case()
    assert not f.step(1)
    assert not f.step(2, 0)
    assert f.o.last_grid == 0
    g = Case()
    assert not g.step(1)
    assert not g.step(3, 1)
    assert not g.o.verified and g.o.last_grid == 0


def test_deadline_and_prior_expiry_are_hard_guards():
    f = Case()
    for q in range(1, 6):
        assert not f.step(q)
    assert not f.step(6, 5)
    assert not f.o.verified and f.o.last_grid == 0


@pytest.mark.parametrize("bad", ["no_submission", "another_write", "no_anchors", "already_verified", "mixed_clock"])
def test_requires_a_fresh_unverified_issued_write(bad):
    f = Case()
    o = f.o
    o.dispatched = expectation_stub = SimpleNamespace(
        signature=f.check.panel.signature,
        epoch=1,
        seq=0,
        ms=0,
        identity=f.check.panel.identity,
        token=f.check.token,
        expected=f.check.expected,
        table=SimpleNamespace(box=f.check.panel.box),
    )
    if bad == "no_submission":
        o.sent.clear()
    if bad == "another_write":
        o.written.clear()
    if bad == "no_anchors":
        o.anchors = ()
    if bad == "already_verified":
        o.verified.add(f.check.token)
    if bad == "mixed_clock":
        expectation_stub.ms += 1
    assert f.method.start(o) is None


def test_raw_conflict_poison_cannot_be_reversed_by_apparently_clean_packet():
    f = Case()
    assert not f.step(1)
    assert not f.step(2, 1, "conflict")
    assert not f.step(3, 2)
    assert not f.o.verified and f.o.last_grid == 0


def test_foreign_owner_and_reset_do_not_reuse_evidence():
    f, g = Case(), Case()
    assert not f.step(1)
    f.o = g.o
    assert not f.step(2, 1)
    assert f.o.last_grid == 0
    g.o._clear()
    assert g.o._reception is None


def test_receipt_has_no_strong_reference_to_image_or_owner():
    from weakref import ref

    f = Case()
    check = f.o._reception
    state, _ = scene(2, source=1)
    sample = SimpleNamespace(stream="s", epoch=1, seq=1, ms=200, image=f.img.copy())
    image = ref(sample.image)
    owner = ref(f.o)
    check.stage(state, sample, state["objects"], state["objects"])
    del sample, f
    assert image() is None and owner() is None
    assert check.take(state) and not check.take(state)


def test_receipt_is_bound_to_exact_delivery():
    f = Case()
    state, _ = scene(2, source=1)
    sample = SimpleNamespace(stream="s", epoch=1, seq=1, ms=200, image=f.img.copy())
    f.check.stage(state, sample, state["objects"], state["objects"])
    assert not f.check.take(dict(state, seq=3))
    assert f.check.closed and not f.check.take(state)
