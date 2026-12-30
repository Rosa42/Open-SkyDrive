"""Synthetic control groups. No screen, model or action access."""

from copy import deepcopy

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .shortcut_guard import ShortcutGuard
    from .visual_bindings import VisualCycle
else:
    from shortcut_guard import ShortcutGuard
    from visual_bindings import VisualCycle


class Group:
    def __init__(self, *, vertical=False, size=2):
        self.guard = ShortcutGuard()
        self.labels = ["Raise", "Mark", "Send"][:size]
        self.keys = ["T", "9", "Shift"][:size]
        self.bindings = [dict(key=k, visible=v) for k, v in zip(self.keys, self.labels, strict=True)]
        self.seq = 0
        self.vertical = vertical

    def step(self, dim=(), *, sent=False, shift=0, omit=(), fade=False, rename=False, **changes):
        frame = np.full((456, 680, 3), (81, 52, 61), np.uint8)
        rows = []
        for i, label in enumerate(self.labels):
            if rename and i == 1:
                label = "Move"
            x, y = (145, 37 + 128 * i) if self.vertical else (32 + i * 210, 188)
            x += shift
            cv.rectangle(frame, (x, y), (x + 166, y + 80), (241 - i * 33, 198, 141 + i * 38), -1)
            cv.putText(frame, label, (x + 21, y + 49), 0, 0.76, (36, 45, 29), 2, cv.LINE_AA)
            if i in dim:
                crop = frame[y : y + 81, x : x + 167]
                crop[:] = crop * 0.5 + 10
            if i not in omit:
                rows.append(
                    dict(
                        id=20 + i,
                        text=label,
                        box=[x + 18, y + 29, x + 99, y + 54],
                        status="observed",
                        evidence=dict(text=dict(seq=self.seq, ms=80 * self.seq)),
                    )
                )
        if fade:
            frame //= 2
        state = dict(objects=rows, epoch=4, ms=80 * self.seq, stream="monitor", seq=self.seq, phase="changing")
        state.update(changes)
        self.last = frame, state
        self.guard.observe(frame, state, self.bindings)
        if sent:
            self.guard.sent(VisualCycle(frame, rows[0], state), state)
        self.seq += 1
        return [self.guard.veto(k) for k in self.keys]

    def calibrate(self):
        assert not any(self.step(sent=True))
        assert not any(self.step((0,), omit=(0,)))
        assert not any(self.step())


@pytest.mark.parametrize("vertical,size", [(False, 2), (True, 3)])
def test_shared_dimming_requires_persistence_and_releases_on_full_return(vertical, size):
    g = Group(vertical=vertical, size=size)
    g.calibrate()
    assert not any(g.step((0,)))
    assert not any(g.step(range(size)))
    assert not any(g.step())
    assert not any(g.step((0,)))
    assert not any(g.step(range(size), omit=range(size)))
    assert all(g.step(range(size), omit=range(size)))
    assert not g.guard.veto("unrelated")
    assert all(g.step((1,)))
    assert not any(g.step())
    assert not any(g.step((1,)))


def test_no_guard_from_an_unexecuted_or_unconfirmed_cycle():
    g = Group()
    g.step()
    prior, state = g.last
    g.step((0,))
    g.guard.sent(VisualCycle(prior, state["objects"][0], state), state)
    for x in [(), (0, 1), (0, 1)]:
        assert not any(g.step(x))
    g.step(sent=True)
    assert not any(g.step((0, 1)))
    assert not any(g.step((0, 1)))


@pytest.mark.parametrize("case", ["missing", "duplicate", "single", "ambiguous"])
def test_insufficient_sibling_evidence(case):
    g = Group(size=1 if case == "single" else 2)
    if case == "duplicate":
        g.bindings[1]["key"] = g.bindings[0]["key"]
    if case == "ambiguous":
        g.bindings.append(dict(key="Q", visible=g.labels[1]))
    g.step(sent=True, omit=(1,) if case == "missing" else ())
    for dim in [(0,), (), (0, 1), (0, 1)]:
        assert not any(g.step(dim))


@pytest.mark.parametrize(
    "change",
    [
        dict(shift=26),
        dict(rename=True),
        dict(fade=True),
        dict(reset="time_gap"),
        dict(epoch=5),
        dict(seq=25),
        dict(ms=9500),
        dict(stream="another"),
    ],
)
def test_scene_gap_stale_position_and_identity_changes_discard_a_veto(change):
    g = Group()
    g.calibrate()
    g.step((0, 1))
    assert all(g.step((0, 1)))
    assert not any(g.step((0, 1), **change))
    assert not any(g.step((0, 1)))


def test_new_legend_terminates_guard_and_inputs_are_not_modified():
    g = Group()
    g.calibrate()
    before = deepcopy(g.bindings)
    g.step((0, 1))
    assert all(g.step((0, 1)))
    assert g.bindings == before
    g.bindings.reverse()
    assert all(g.step((0, 1)))
    g.bindings[0]["key"] = "W"
    assert not any(g.step((0, 1)))
