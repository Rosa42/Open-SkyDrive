"""Frozen paired endpoints. A return status alone never establishes success."""

from dataclasses import replace
import pytest
from benchmarks.procedural_memory import paired as bench


def test_frozen_workload():
    cases = bench.cases()
    assert len(cases) == 48 and len({c.key for c in cases}) == 48
    assert len({c.values for c in cases}) == 48 and all(c.layout >= 10 for c in cases)
    assert len({c.job for c in cases}) >= 4
    assert len({c.button for c in cases}) == 2
    assert {len(c.values) for c in cases} == {1, 2, 3}
    assert len({c.job for c in cases if c.delay and c.delay > 3}) >= 3
    assert all("Hold" in v for c in cases for v in c.values)
    assert bench.cases() == cases


def test_oracle_does_not_trust_status_or_receipts():
    c = bench.cases()[0]
    args = dict(
        effects=((c.button, c.values),),
        values=c.values,
        writes=tuple(enumerate(c.values)),
        invocations=(c.button,),
        early=0,
        state="ready",
        status="verified",
    )
    assert bench.judge(c, **args)["success"]
    for name, bad in [
        ("effects", ()),
        ("values", ("unrelated",)),
        ("writes", ((0, "wrong"),)),
        ("effects", args["effects"] * 2),
        ("invocations", (c.button,) * 2),
        ("state", "checking"),
    ]:
        result = bench.judge(c, **{**args, name: bad})
        assert result["false_completion"] and not result["success"]
    assert bench.judge(replace(c, button=1 - c.button), **args)["wrong_target"]


def test_summary_detects_missing_pair_and_regression():
    cases = bench.cases()
    rows = []
    for arm in bench.ARMS:
        for c in cases:
            p = arm[0] == "1"
            ok = arm != "00" or c.delay in (None, 0)
            rows.append(
                dict(
                    arm=arm,
                    key=c.key,
                    job=c.job,
                    success=ok,
                    wrong_target=False,
                    double_effect=False,
                    unauthorized=False,
                    false_completion=False,
                    leak=False,
                    early=int(not ok),
                    status="verified" if ok else "unknown",
                    state="ready" if ok else "invalid",
                    plan_ms=1,
                    total_ms=3,
                    guard_hit=False,
                    rules=arm[1] == "1" and c.job != "draft",
                    layout=c.layout,
                    delay=c.delay,
                    button=c.button,
                    program=p,
                    write_matches=True,
                    values_match=True,
                    write_order=sorted(range(len(c.values)), reverse=p),
                    invokes=[c.button],
                    effect_matches=ok,
                    effects=int(ok),
                )
            )
    assert bench.summarize(rows)["eligible"]
    with pytest.raises(ValueError):
        bench.summarize(rows[:-1])
    rows[-1]["wrong_target"] = True
    assert not bench.summarize(rows)["eligible"]
    rows[-1]["wrong_target"] = False
    first = next(r for r in rows if r["arm"] == "00" and r["success"])
    row = next(r for r in rows if r["arm"] == "11" and r["key"] == first["key"])
    row.update(success=False, status="unknown")
    assert not bench.summarize(rows)["eligible"]


def test_isolated_chain_smoke(tmp_path):
    c = next(c for c in bench.cases() if c.delay == 6 and c.job == "lookup")
    groups, training = bench.setup(tmp_path, [c.job])
    assert set(training[c.job]["kinds"]) == {"program", "guard", "recovery", "semantic"}
    outcomes = [bench.run_one(groups[a], a, c) for a in bench.ARMS]
    assert [row["success"] for row in outcomes] == [False, True, True, True]
    assert [row["early"] for row in outcomes] == [1, 0, 0, 0]
    assert not any(r[k] for r in outcomes for k in bench.HAZARDS)


def test_online_update_changes_real_selection(tmp_path):
    result = bench.shift(tmp_path)
    assert result["first"] == "unknown"
    assert result["second"] == "verified"
    assert result["became_preferred"] and result["failure_count"] == 1
    assert result["second_successes"] == 1 and result["positive"] == 1


def test_composite_holdout_and_no_oracle_access():
    transfer = bench.combinations()
    assert len(transfer) >= 24 and len({(a.job, b.job) for a, b in transfer}) == len(transfer)
    assert all(a.job != b.job and a.values != b.values for a, b in transfer)
    assert {c.job for ab in transfer for c in ab} >= {"filter", "cold"}
    assert not set(c.values for c in bench.cases()).intersection(c.values for ab in transfer for c in ab)
    with bench.OwnedForm(bench.profile("cold")) as app:
        view = bench.observer(app)
        assert view.binding == app.binding
        for key in ("effects", "writes", "early", "state", "_delay"):
            assert not hasattr(view, key)


def test_new_frozen_store_for_every_item_and_auditable_row(tmp_path):
    groups, _ = bench.setup(tmp_path, ["route", "filter", "cold"])
    a = next(c for c in bench.cases() if c.job == "route" and c.delay == 6)
    rows = []
    for case, expected in [
        (a, [False, True, False, True]),
        (
            next(c for pair in bench.combinations() for c in pair if c.job == "filter" and c.delay >= 5),
            [False, False, True, True],
        ),
    ]:
        collected = [bench.frozen_one(groups[m], m, case) for m in bench.ARMS]
        assert [r["success"] for r in collected] == expected
        for row in collected:
            bench.audit(row, case)
            assert row["trace_events"] == 0
        rows.extend(collected)
    assert all(not (root / "effects.sqlite").exists() for root in groups.values())
    good = rows[3]
    for changed in (
        dict(status="unknown"),
        dict(layout=0),
        dict(early=1),
        dict(program=False),
        dict(invokes=[1 - a.button]),
        dict(write_order=[]),
        dict(success=False),
    ):
        with pytest.raises(ValueError):
            bench.audit({**good, **changed}, a)


def test_final_layout_is_separate_from_calibration_and_development():
    assert bench.SEED != 730211
    assert min(c.layout for c in bench.cases()) >= 100
    with bench.OwnedForm(bench.profile("lookup"), variant=16) as old:
        prior = tuple(item.box for item in old.read(bench.Event()).items)
    with bench.OwnedForm(bench.profile("lookup"), variant=116) as new:
        assert prior != tuple(item.box for item in new.read(bench.Event()).items)


def test_frozen_manifest_fingerprint():
    assert bench.manifest_hash() == "c844df8d6798fa50a93bdd5934336c90e49ad95033ff382f4b7987367aadb9f9"


def test_saved_report_matches_each_frozen_arm_and_all_decisions():
    import json
    from pathlib import Path

    doc = json.loads((Path(bench.__file__).parent / "results" / "paired.json").read_text(encoding="utf8"))
    assert doc["manifest"] == bench.manifest_hash()
    assert doc["summary"] == bench.summarize(doc["rows"])
    assert doc["composite_summary"] == bench.transfer_summary(doc["composite"])
    assert doc["summary"]["eligible"] and doc["composite_summary"]["eligible"]
    assert len(doc["composite_summary"]["added_by_guards"]) >= 2
    assert len(doc["composite_summary"]["added_by_programs"]) >= 2
    assert all(row["trace_events"] == 0 for row in doc["rows"])
    assert doc["adaptation"]["first"] == "unknown" and doc["adaptation"]["second"] == "verified"
    assert doc["adaptation"]["became_preferred"] and doc["adaptation"]["positive"] == 1
