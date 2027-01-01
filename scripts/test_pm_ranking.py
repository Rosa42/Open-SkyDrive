"""A3 behavior checks against the persistent ranker, without mocked clocks or model usage."""

from uuid import uuid4

import pytest

from procedural_memory.catalog import Catalog
from procedural_memory.contract import Draft, Pattern

DAY = 86_400_000


def uid():
    return uuid4().hex


@pytest.fixture
def library(tmp_path):
    c = Catalog(tmp_path / "rank.sqlite")
    profile = uid()

    def add(button=0, *, kind="program", when="any", wait_for="none", now=0):
        p = Pattern(kind, () if kind == "guard" else (0,), button, wait_for, when)
        return c.publish(Draft(profile, p, (uid(),)), approved=True, validation=uid(), now=now)

    return c, profile, add


def test_cold_start_frequency_bias_and_votes(library):
    c, profile, add = library
    stale = add()
    good = add(1)
    for i in range(14):
        run = uid()
        c.record(stale, run, "failure", now=i)
        c.feedback(stale, run, True, now=i)
    for i in range(6):
        c.record(good, uid(), "success", now=i)
    fresh = add(2, now=15)
    assert [r.mid for r in c.rank(profile, now=16, policy="static")] == [stale, good, fresh]
    assert [r.mid for r in c.rank(profile, now=16, policy="frequency")] == [stale, good, fresh]
    assert [r.mid for r in c.rank(profile, now=16)] == [good, fresh, stale]
    assert c.rank(uid(), now=16) == []
    none = c.stats(good, now=16)
    assert none["feedback_rate"] is None and none["score"] > 0.5
    assert c.stats(stale, now=16)["score"] < 0.5
    c.record(good, uid(), "failure", now=17)
    assert c.rank(profile, now=18)[0].mid == good


def test_recency_and_reversal(library):
    c, profile, add = library
    first, second = add(), add(1)
    for i in range(24):
        c.record(first, uid(), "success", now=i)
        c.record(second, uid(), "failure", now=i)
    assert c.rank(profile, now=DAY)[0].mid == first
    for i in range(6):
        c.record(first, uid(), "failure", now=14 * DAY + i)
        c.record(second, uid(), "success", now=14 * DAY + i)
    assert c.rank(profile, now=15 * DAY)[0].mid == second
    assert c.stats(first, now=15 * DAY)["recent_use_count"] == 6
    assert c.stats(second, now=15 * DAY)["recent_success_count"] == 6


def test_guard_never_sleeps_or_competes(library):
    c, profile, add = library
    g1 = add(kind="guard", when="checking", wait_for="valid")
    g2 = add(kind="guard", when="invalid")
    add(kind="guard", when="invalid", button=1)
    add(kind="recovery", when="invalid")
    add(kind="semantic")
    m = add()
    c.maintain(now=60 * DAY)
    assert c.get(m).status == "sleeping"
    assert c.rank(profile, now=61 * DAY) == []
    assert {g.mid for g in c.guards(profile, 0)} == {g1, g2}
    with pytest.raises(ValueError):
        c.pause(g1, now=61 * DAY)
    with pytest.raises(ValueError):
        c.revalidate(m, approved=False, validation=uid(), now=61 * DAY)
    c.revalidate(m, approved=True, validation=uid(), now=61 * DAY)
    assert c.rank(profile, now=61 * DAY)[0].mid == m
    c.pause(m, now=61 * DAY)
    assert c.rank(profile, now=61 * DAY) == []
    c.revoke(g1)
    assert [g.mid for g in c.guards(profile, 0)] == [g2]


def test_unknown_never_earns_success_and_feedback_is_bounded(library):
    c, profile, add = library
    unknown, cold, good = add(), add(1), add(2)
    for i in range(10):
        run = uid()
        c.record(unknown, run, "unknown", now=i)
        c.feedback(unknown, run, True, now=i)
    for i in range(3):
        run = uid()
        c.record(good, run, "success", now=i)
        c.feedback(good, run, False, now=i)
    assert [r.mid for r in c.rank(profile, now=11)] == [good, cold, unknown]
    assert c.stats(unknown, now=11)["verified_success_rate"] is None


def test_sparse_ratings_whose_absence_is_neutral(library):
    c, profile, add = library
    m, n = add(), add(1)
    for i in range(5):
        r = uid()
        c.record(m, r, "success", now=i)
        c.record(n, r, "success", now=i)
    assert c.stats(m, now=10)["score"] == c.stats(n, now=10)["score"]
    c.feedback(n, r, True, now=11)
    assert c.rank(profile, now=12)[0].mid == n
    c.feedback(n, r, False, now=13)
    assert c.rank(profile, now=14)[0].mid == m
