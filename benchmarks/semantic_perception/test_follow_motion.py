"""Synthetic geometry checks for post-authorization pointer placement."""

from types import SimpleNamespace

import pytest

if __package__:
    from .continuous_target import FollowMotion
else:
    from continuous_target import FollowMotion


PLAN = dict(targets=["Elm", "Pine"], release=["Rest"], avoid=["Birch"])
MATCH = dict(label="Elm", target=7)


def read(
    window,
    seq,
    x,
    y=85,
    *,
    peers=None,
    extra=(),
    w=100,
    h=50,
    support=3,
    delta=60,
    moving=True,
    phase="change",
    epoch=2,
    stream="feed",
    reset=None,
    valid=True,
):
    box = [x - w // 2, y - h // 2, x + w // 2, y + h // 2]
    regions = [dict(box=box)] if moving else []
    regions.extend(dict(box=b) for b in ([[24, 60, 124, 110]] if peers is None else peers))
    state = dict(
        seq=seq,
        stream=stream,
        epoch=epoch,
        ms=seq * delta,
        phase=phase,
        width=640,
        height=320,
        regions=regions,
        objects=list(extra),
        reset=reset,
    )
    tracker = SimpleNamespace(
        box=tuple(box),
        support=support,
        seq=seq,
        ms=state["ms"],
        epoch=epoch,
        reason=None if valid else "lost",
        max_gap_ms=250,
    )
    return window.update(state, tracker, PLAN, MATCH)


def started():
    window = FollowMotion()
    assert read(window, 1, 270) == (270, 85)
    assert read(window, 2, 282) == (282, 85)
    return window


def test_lead_is_bounded_by_the_current_target_and_never_reused_as_measurement():
    window = started()
    assert read(window, 3, 294) == (300, 85)
    assert read(window, 4, 306) == (312, 85)
    fast = FollowMotion()
    for i, x in enumerate((225, 257, 289), 1):
        point = read(fast, i, x)
    assert point == (299, 85)


def test_direction_independent_and_per_axis_safe():
    window = FollowMotion()
    for i in (1, 2, 3):
        point = read(window, i, 400 - 10 * i, 180 + 8 * i, peers=[[30, 10, 130, 60]])
    assert point == (370, 208)  # Only vertical travel increases clearance.
    for i in (4, 5, 6):
        point = read(window, i, 400 - 10 * i, 180 + 8 * i, peers=[[485, 16, 585, 66]])
    assert point == (335, 232)


@pytest.mark.parametrize(
    "overrides",
    [
        dict(x=280),
        dict(x=315),
        dict(x=283),
        dict(seq=4),
        dict(delta=160),
        dict(w=98),
        dict(stream="other"),
        dict(epoch=3),
        dict(phase="baseline"),
        dict(reset="layout"),
        dict(moving=False),
        dict(valid=False),
        dict(support=2),
        dict(peers=[]),
        dict(peers=[[398, 158, 498, 208]]),
        dict(peers=[[257, 68, 357, 118]]),
        dict(peers=[[140, 14, 240, 64]]),  # Too near the swept footprint.
    ],
)
def test_no_offset_through_loss_turn_unsupported_measurement_or_competition(overrides):
    args = dict(seq=3, x=294)
    args.update(overrides)
    assert read(started(), **args) == (args["x"], 85)


@pytest.mark.parametrize("label", ["Pine", "Birch", "Rest"])
def test_newly_visible_text_can_veto_a_direction_even_on_a_small_object(label):
    other = dict(id=15, status="moved", box=[425, 30, 475, 57], text_rows=[dict(text=label)])
    assert read(started(), 3, 294, extra=[other]) == (294, 85)


def test_known_object_class_or_ambiguous_current_identity_can_veto_the_offset():
    for obj in (
        dict(id=24, label="Pine", box=[410, 31, 440, 64], status="tracked"),
        dict(id=7, status="reappeared"),
        dict(id=8, status="ambiguous", text="Elm", box=[256, 72, 329, 94]),
    ):
        assert read(started(), 3, 294, extra=[obj]) == (294, 85)


def test_interrupted_support_cannot_bridge_to_the_next_measurement():
    window = started()
    assert read(window, 3, 294, support=1) == (294, 85)
    assert read(window, 4, 306) == (306, 85)
    assert read(window, 5, 318) == (318, 85)
    assert read(window, 6, 330) == (336, 85)
