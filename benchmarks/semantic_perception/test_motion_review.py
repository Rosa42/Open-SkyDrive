"""Synthetic ordered observations. No window, model or output device."""

from types import SimpleNamespace

import pytest

from freefall.perception.trajectory_forecast import Trajectory, Sample
from motion_review import Review
from run_local import dispatch


def sample(i, x, y=10, *, ms=None, support=3, session=1):
    return Sample(
        ("stream", 11, 3, 0, session), i, float(ms if ms is not None else 100 * i), (x, y, x + 20, y + 20), support
    )


def test_prediction_uses_only_prior_samples_and_true_intervals():
    t = Trajectory()
    assert t.observe(sample(1, 30)) is None
    f = t.observe(sample(2, 50))
    assert f.seq == 2 and f.at(275) == pytest.approx((75, 20))
    assert f.at(200) is None and f.at(451) is None
    assert f.at(float("nan")) is None
    g = t.observe(sample(3, 45, ms=274))
    assert f.at(275) == pytest.approx((75, 20))
    assert g.velocity[0] < 0


@pytest.mark.parametrize("change", ["gap", "epoch", "support", "back", "skip", "resize", "uncertain"])
def test_never_borrow_a_target_or_carry_velocity_across_a_break(change):
    t = Trajectory()
    t.observe(sample(1, 10))
    good = sample(2, 20)
    bad = dict(
        gap=sample(2, 20, ms=355),
        epoch=sample(2, 20, session=2),
        support=sample(2, 20, support=1),
        back=sample(2, 20, ms=99),
        skip=sample(3, 20),
        resize=Sample(good.scope, 2, 200, (0, 0, 23, 20), 3),
        uncertain=sample(2, 20, ms=float("nan")),
    )[change]
    assert t.observe(bad) is None
    if change in ("support", "uncertain"):
        assert t.observe(sample(3, 30)) is None


def window(i, x, *, epoch=4, revision=7, op="move", support=3):
    command = dict(op=op, points=[[x, 25]])
    if op == "follow":
        command["target"] = 11
    obs = dict(event="perimeter", seq=i, box=[x - 10, 15, x + 10, 35], support=support, point=[x, 25])
    p = dict(
        event="proposed",
        command=command,
        proposal_id=i,
        seq=i,
        decision_id=2,
        epoch=epoch,
        revision=revision,
        observed_ms=i * 100.0,
        expires_ms=i * 100.0 + 150,
        command_sha256=str(i),
    )
    a = dict(
        event="sent", proposal_id=i, seq=i, op=op, decision_id=2, command_sha256=str(i), dispatch_ms=i * 100.0 + 45
    )
    return [obs, p, a] if op == "move" else [p, a]


def run(sets, delay=52):
    review = Review()
    for rows in sets:
        for e in rows:
            review.record(e, lambda e=e: 100 * e["seq"] + delay)
    return review.finish()


def sequence():
    return [window(1, 20, op="follow"), window(2, 30), window(3, 40), window(4, 50)]


def test_prequential_one_frame_scoring_and_right_censor():
    report = run(sequence())
    assert report["forecasts"] == 2 and report["matched"] == 1 and report["censored"] == 1
    assert report["mae_px"]["velocity"] == 0 and report["mae_px"]["hold"] == 10
    assert report["mae_px"]["pointer"] == 10
    assert report["late"] == 0 and report["opportunities"] == 3


@pytest.mark.parametrize(
    "case",
    [
        "lost",
        "revised",
        "rebased",
        "mismatch",
        "denied",
        "bad_support",
        "late",
        "wrong_point",
        "missing",
        "new_hold",
        "exception",
    ],
)
def test_unknown_is_not_a_zero_error_or_a_success(case):
    sets = sequence()
    end = sets[-1]
    if case == "lost":
        end[:] = [dict(event="safety_release", seq=4)]
    if case == "revised":
        end[1]["revision"] += 1
    if case == "rebased":
        end[1]["epoch"] += 1
    if case == "mismatch":
        end[-1]["command_sha256"] = "stale"
    if case == "denied":
        end[-1]["event"] = "denied"
    if case == "bad_support":
        end[0]["support"] = 1
    if case == "wrong_point":
        end[0]["point"] = [40, 25]
    if case == "missing":
        end.pop(0)
    if case == "new_hold":
        sets[-1] = window(4, 30, op="follow")
    if case == "exception":
        end[0]["box"] = None
    report = run(sets, 100 if case == "late" else 52)
    assert report["matched"] == 0 and report["mae_px"] == {}
    assert report["forecasts"] == report["late"] + report["censored"]
    if case == "late":
        assert report["late"] == 1


def test_drag_order_and_failure_are_identical_with_optional_measurement():
    cmd = dict(op="drag", points=[[40, 31], [180, 31]])

    def perform(spans, fail):
        out = []

        def move(*xy):
            out.append(("move", *xy))
            if fail and len(out) > 2:
                raise ValueError("refused")

        host = SimpleNamespace(move=move, down=lambda: out.append(("down",)), up=lambda: out.append(("up",)))
        if fail:
            with pytest.raises(ValueError, match="refused"):
                dispatch(host, cmd, spans=spans)
        else:
            dispatch(host, cmd, spans=spans)
        return out

    for fail in (True, False):
        calls = []
        assert perform(calls, fail) == perform(None, fail) == [tuple(row[0]) for row in calls]
        assert calls[-1][0] == ("up",)
        assert all(before <= after for _, before, after, _ in calls)
        assert any(not ok for *_, ok in calls) == fail
