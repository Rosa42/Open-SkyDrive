"""Approval and evidence deletion through the same APIs used by the CLI."""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import replace
import json
from uuid import uuid4

import pytest

from procedural_memory.contract import Draft, Profile, STATES
from procedural_memory.release import Proof, Release, Trial, ensure_current
from procedural_memory.trace import RETENTION_MS, TraceStore

APP = Profile("sample.exe/window", "v1", "run", ("Input",), ("Run",), {k: k.title() for k in STATES[:-1]})
CLEAN = ("edit idle", "checking", "valid", "invoke valid", "ready")
CORRECTION = ("edit idle", "checking", "invoke checking", "invalid", "valid", "invoke valid", "ready")


def record(store, sequence=CLEAN, *, origin=None, mode="demo"):
    sid = store.start(APP, mode, consent=True, now=0, origin=origin)
    for i, text in enumerate(sequence, 1):
        kind, sep, state = text.partition(" ")
        if sep:
            store.append(sid, i, kind, 0, state, now=i)
        else:
            store.append(sid, i, "state", -1, kind, now=i)
    store.finish(sid, now=10)
    return sid


def draft(release, kind="program"):
    return next(d for d in release.drafts(now=10) if d.pattern.kind == kind)


def report(d, now=10):
    start = "idle" if d.pattern.wait_for == "none" and d.pattern.kind != "guard" else "valid"
    tests = [(start, "invoke", "ready", 1), (start, "wait", start, 0)]
    if d.pattern.wait_for == "valid":
        tests.append(("checking", "wait", "valid", 0))
    if d.pattern.kind in ("guard", "recovery"):
        tests.append((d.pattern.when, "invoke", "invalid", 0))
    return Proof.for_draft(d, now=now, trials=tuple(Trial(uuid4().hex, *t) for t in tests))


def publish(r, d, **kwargs):
    return r.publish(d, APP, report(d), approved=True, now=11, **kwargs)


def test_standalone_source_approval_report_round_trip(tmp_path):
    sid = record(TraceStore(tmp_path / "traces.sqlite"))
    r = Release(tmp_path)
    d = draft(r)
    p = report(d)
    path = tmp_path / "report.json"
    p.dump(path)
    assert Proof.load(path) == p and json.loads(path.read_text(encoding="utf8")) == p.as_dict()
    for flag in (False, 1, None):
        with pytest.raises(ValueError):
            r.publish(d, APP, p, approved=flag, now=11)
    assert not r.catalog.entries()
    mid = r.publish(d, APP, p, approved=True, now=11)
    assert r.publish(d, APP, p, approved=True, now=12) == mid
    reopened = Release(tmp_path)
    entry = reopened.catalog.get(mid)
    assert entry.validation == p.key and reopened.review(entry.validation) == p
    assert entry.sources == (sid,)
    with pytest.raises(ValueError):
        r.publish(d, APP, p, approved=True, retain=True, now=12)


def test_stale_or_fabricated_scope_and_evidence_fail_closed(tmp_path):
    r = Release(tmp_path)
    s1 = record(r.store)
    d = draft(r)
    p = report(d)
    other = replace(APP, version="v2")
    altered = Draft(other.key, d.pattern, d.sources)
    fake = replace(d, sources=(uuid4().hex,))
    for candidate, app, proof in (
        (d, APP, True),
        (d, APP, report(draft(r, "semantic"))),
        (d, APP, report(d, now=9)),
        (d, APP, report(d, now=12)),
        (d, other, p),
        (altered, other, report(altered)),
        (fake, APP, report(fake)),
    ):
        with pytest.raises(ValueError):
            r.publish(candidate, app, proof, approved=True, now=11)
    s2 = record(r.store)
    assert draft(r).sources == (s1, s2)
    with pytest.raises(ValueError):
        r.publish(d, APP, p, approved=True, now=12)
    with pytest.raises(ValueError):
        r.publish(draft(r), APP, p, approved=True, now=12)
    with pytest.raises(ValueError):
        r.publish(draft(r), APP, report(draft(r)), approved=True, now=RETENTION_MS)
    assert not r.catalog.entries()


@pytest.mark.parametrize(
    "seq,kind",
    [
        (CLEAN, "program"),
        (CLEAN, "semantic"),
        (CORRECTION, "guard"),
        (CORRECTION, "recovery"),
        (("edit idle", "invoke idle", "ready"), "program"),
        (("edit idle", "invoke invalid", "invalid"), "guard"),
    ],
)
def test_each_required_control_has_to_be_observed(tmp_path, seq, kind):
    r = Release(tmp_path)
    record(r.store, seq)
    d = draft(r, kind)
    p = report(d)
    for index, trial in enumerate(p.trials):
        with pytest.raises(ValueError):
            missing = replace(p, trials=p.trials[:index] + p.trials[index + 1 :])
            r.publish(d, APP, missing, approved=True, now=11)
        with pytest.raises(ValueError):
            bad = replace(trial, effects=1 - trial.effects)
            changed = replace(p, trials=p.trials[:index] + (bad,) + p.trials[index + 1 :])
            r.publish(d, APP, changed, approved=True, now=11)
    assert not r.catalog.entries()
    assert r.publish(d, APP, p, approved=True, now=11)


def test_no_ambiguous_fields_raw_text_or_run_reuse(tmp_path):
    r = Release(tmp_path)
    sid = record(r.store)
    d = draft(r)
    p = report(d)
    data = p.as_dict()
    trial = data["trials"][0]
    path = tmp_path / "bad.json"
    for obj in [
        dict(data, approved=True),
        dict(data, trials=[dict(trial, effects=True)] + data["trials"][1:]),
        dict(data, trials=[dict(trial, before="raw text")] + data["trials"][1:]),
        dict(data, trials=[dict(trial, run=sid)] + data["trials"][1:]),
        dict(data, trials=[trial] * 3),
        dict(data, checked=False),
    ]:
        path.write_text(json.dumps(obj), encoding="utf8")
        with pytest.raises(ValueError):
            Proof.load(path)
    path.write_text('{"checked":11,' + json.dumps(data)[1:], encoding="utf8")
    with pytest.raises(ValueError):
        Proof.load(path)
    mid = r.publish(d, APP, p, approved=True, now=11)
    r.catalog.pause(mid, now=12)
    for proof in (p, replace(p, checked=14), report(d, now=11), report(draft(r, "semantic"), now=13)):
        with pytest.raises(ValueError):
            r.revalidate(mid, APP, proof, approved=True, now=14)
    assert not r.catalog.rank(APP.key, now=14)
    r.revalidate(mid, APP, report(d, now=15), approved=True, now=16)
    assert r.catalog.rank(APP.key, now=16)[0].mid == mid


def test_withdraw_before_physical_cleanup_and_restart_through_alias(tmp_path, monkeypatch):
    r = Release(tmp_path)
    sid = record(r.store)
    alias = record(r.store, origin=sid)
    d = draft(r)
    mid = publish(r, d)
    run = uuid4().hex
    r.catalog.record(mid, run, "success", now=12)
    r.catalog.feedback(mid, run, True, now=13)
    new = r.publish(d, APP, report(d, now=14), approved=True, now=15, replace=mid)
    proofs = [e.validation for e in r.catalog.entries()]

    def fail_after_revoke(session):
        assert r.catalog.revoked_source(sid) and r.catalog.revoked_source(alias)
        raise OSError("simulated interruption")

    monkeypatch.setattr(r.store, "delete", fail_after_revoke)
    with pytest.raises(OSError):
        r.delete(alias, now=17)
    assert not r.catalog.entries()
    assert r.catalog.stats(mid, now=18)["use_count"] == 0
    with pytest.raises(ValueError):
        r.catalog.rollback(new, approved=True, now=18)
    restart = Release(tmp_path)
    assert not restart.drafts(now=18)
    with pytest.raises(ValueError):
        restart.publish(d, APP, report(d, now=18), approved=True, now=19)
    restart.maintain(now=19)
    restart.delete(alias, now=20)
    assert not restart.store.sessions()
    for validation in proofs:
        with pytest.raises(ValueError):
            restart.review(validation)


def test_expiry_deletes_raw_only_for_separately_retained_abstract_memory(tmp_path):
    r = Release(tmp_path)
    sid = record(r.store)
    alias = record(r.store, origin=sid)
    d = draft(r)
    keep = publish(r, d, retain=True)
    drop = publish(r, draft(r, "semantic"))
    assert not r.maintain(now=RETENTION_MS - 1)["expired"]
    r.maintain(now=RETENTION_MS)
    assert not r.store.events(sid) and not r.store.sessions()
    assert r.catalog.get(drop).status in ("revoked", "withdrawn")
    assert r.catalog.rank(APP.key, now=RETENTION_MS)[0].mid == keep
    restart = Release(tmp_path)
    restart.catalog.pause(keep, now=RETENTION_MS + 1)
    restart.revalidate(keep, APP, report(d, RETENTION_MS + 2), approved=True, retain=True, now=RETENTION_MS + 3)
    restart.delete(alias, now=RETENTION_MS + 4)
    assert restart.catalog.get(keep).status == restart.catalog.get(drop).status == "withdrawn"


def test_concurrent_delete_and_publication_have_no_active_survivors(tmp_path):
    r = Release(tmp_path)
    sid = record(r.store)
    d = draft(r)
    other = Release(tmp_path)
    with ThreadPoolExecutor(max_workers=2) as workers:
        pending = workers.submit(publish, r, d)
        workers.submit(other.delete, sid, now=12).result()
        try:
            pending.result()
        except ValueError:
            pass
    assert not Release(tmp_path).catalog.entries() and not r.store.sessions()


def test_catalog_rejection_rolls_back_approval_and_reserved_trial_ids(tmp_path):
    r = Release(tmp_path)
    record(r.store)
    d = draft(r)
    old = publish(r, d)
    epoch = r.catalog.epoch()
    proof = report(d, now=12)
    with pytest.raises(ValueError):
        r.publish(d, APP, proof, approved=True, now=13)
    assert r.catalog.epoch() == epoch
    with pytest.raises(ValueError):
        Release(tmp_path).review(proof.key)
    new = r.publish(d, APP, proof, approved=True, now=14, replace=old)
    assert r.catalog.get(new).validation == proof.key


def test_deletion_erases_historical_trials_but_not_independent_sessions(tmp_path):
    r = Release(tmp_path)
    first = record(r.store, mode="routine")
    second = record(r.store, mode="routine")
    d = draft(r)
    old = report(d)
    fresh = report(d, now=13)
    mid = r.publish(d, APP, old, approved=True, now=11, retain=True)
    r.revalidate(mid, APP, fresh, approved=True, now=15)
    path = tmp_path / "reviews.sqlite"
    for proof in old, fresh:
        assert proof.trials[0].run.encode() in path.read_bytes()
    r.delete(first, now=16)
    assert r.store.exists(second) and not r.drafts(now=17)
    for proof in old, fresh:
        with pytest.raises(ValueError):
            r.review(proof.key)
        assert proof.trials[0].run.encode() not in path.read_bytes()


def test_interrupted_expiry_resumes_without_extending_retention(tmp_path, monkeypatch):
    r = Release(tmp_path)
    sid = record(r.store)
    mid = publish(r, draft(r))

    def interrupt(_):
        raise OSError("interrupted")

    monkeypatch.setattr(r.store, "delete", interrupt)
    with pytest.raises(OSError):
        r.maintain(now=RETENTION_MS)
    reopened = Release(tmp_path)
    assert reopened.catalog.get(mid).status == "withdrawn" and reopened.store.events(sid)
    assert reopened.maintain(now=RETENTION_MS + 1)["resumed"] == 1
    assert not reopened.store.events(sid)
    assert not reopened.maintain(now=RETENTION_MS + 2)["resumed"]


def test_existing_trace_marker_prevents_silent_catalog_reset(tmp_path):
    r = Release(tmp_path)
    record(r.store)
    publish(r, draft(r))
    (tmp_path / "catalog.sqlite").unlink()
    (tmp_path / "reviews.sqlite").unlink()
    with pytest.raises(ValueError):
        Release(tmp_path)
    assert not (tmp_path / "catalog.sqlite").exists()


def test_online_validation_reads_only_approvals_under_publication_lock(tmp_path):
    r = Release(tmp_path)
    sid = record(r.store)
    short = publish(r, draft(r))
    keep = publish(r, draft(r, "semantic"), retain=True)
    identity = r.catalog.identity()
    path = tmp_path / "reviews.sqlite"
    stamp = path.stat().st_mtime_ns
    with r.catalog.publication_lock(identity, r.catalog.epoch()):
        ensure_current(tmp_path, identity, (short, keep), now=RETENTION_MS - 1)
        ensure_current(tmp_path, identity, (keep,), now=RETENTION_MS)
        for mids, now in (((short, keep), RETENTION_MS), ((keep,), 10), ((uuid4().hex,), 11)):
            with pytest.raises(ValueError):
                ensure_current(tmp_path, identity, mids, now=now)
        with pytest.raises(ValueError):
            ensure_current(tmp_path, uuid4().hex, (), now=11)
    assert path.stat().st_mtime_ns == stamp
    r.delete(sid, now=RETENTION_MS + 1)
    with pytest.raises(ValueError):
        ensure_current(tmp_path, identity, (keep,), now=RETENTION_MS + 2)
    path.unlink()
    with pytest.raises(ValueError):
        ensure_current(tmp_path, identity, (), now=RETENTION_MS + 2)
    assert not path.exists()


def test_online_expiry_uses_earliest_origin_not_latest_alias_or_reapproval(tmp_path):
    r = Release(tmp_path)
    source = r.store.start(APP, "routine", consent=True, now=0)
    r.store.finish(source, now=2)
    sid = r.store.start(APP, "demo", consent=True, origin=source, now=20)
    r.store.append(sid, 1, "edit", 0, "idle", now=21)
    r.store.append(sid, 2, "invoke", 0, "idle", now=22)
    r.store.append(sid, 3, "state", -1, "ready", now=23)
    r.store.finish(sid, now=24)
    d = next(d for d in r.drafts(now=25) if d.pattern.kind == "program")
    assert d.sources == (sid,)
    mid = r.publish(d, APP, report(d, now=26), approved=True, now=27)
    r.revalidate(mid, APP, report(d, now=28), approved=True, now=29)
    (tmp_path / "traces.sqlite").unlink()
    ensure_current(tmp_path, r.catalog.identity(), (mid,), now=RETENTION_MS - 1)
    with pytest.raises(ValueError):
        ensure_current(tmp_path, r.catalog.identity(), (mid,), now=RETENTION_MS)
    assert not (tmp_path / "traces.sqlite").exists()


@pytest.mark.parametrize("name", ["traces.sqlite", "catalog.sqlite", "reviews.sqlite"])
def test_missing_or_empty_library_component_is_not_reinitialized(tmp_path, name):
    with pytest.raises((OSError, ValueError)):
        Release(tmp_path / "missing")
    r = Release(tmp_path)
    record(r.store)
    publish(r, draft(r))
    path = tmp_path / name
    path.unlink()
    with pytest.raises((OSError, ValueError)):
        Release(tmp_path)
    path.touch()
    with pytest.raises((OSError, ValueError)):
        Release(tmp_path)


@pytest.mark.parametrize("paused", [False, True])
def test_pending_erasure_immediately_ends_consent(tmp_path, monkeypatch, paused):
    r = Release(tmp_path)
    store = TraceStore(tmp_path / "traces.sqlite")
    session = store.start(APP, "routine", now=1, consent=True)
    if paused:
        store.pause(session)

    def full(*a):
        raise OSError

    monkeypatch.setattr(r.store, "delete", full)
    with pytest.raises(OSError):
        r.delete(session, now=2)
    assert not store.active(session, now=3)
    with pytest.raises(ValueError):
        store.resume(session, consent=True, now=3)
    with pytest.raises(ValueError):
        store.append(session, 1, "edit", 0, "idle", now=3)
    with pytest.raises(ValueError):
        store.start(APP, "demo", consent=True, now=3, origin=session)
    assert Release(tmp_path).maintain(now=4)["resumed"] == 1
    assert not store.sessions()


def test_expired_rollback_leaves_valid_retained_version_active(tmp_path):
    r = Release(tmp_path)
    record(r.store)
    d = draft(r)
    old = publish(r, d)
    new = r.publish(d, APP, report(d, now=12), approved=True, retain=True, now=13, replace=old)
    with pytest.raises(ValueError):
        r.rollback(new, approved=True, now=RETENTION_MS)
    assert r.catalog.get(new).status == "active"
    assert r.rollback(new, approved=True, now=14) == old


def test_too_many_active_sequences_requires_review_without_silently_hiding_a_winner(tmp_path):
    from itertools import permutations
    from procedural_memory.contract import Pattern

    app = replace(APP, fields=("One", "Two", "Three", "Four"))
    r = Release(tmp_path)
    for i, order in enumerate(permutations(range(4))):
        sid = r.store.start(app, "demo", consent=True, now=0)
        for j, slot in enumerate(order, 1):
            r.store.append(sid, j, "edit", slot, "idle", now=j)
        r.store.append(sid, 5, "state", -1, "valid", now=5)
        r.store.append(sid, 6, "invoke", 0, "valid", now=6)
        r.store.append(sid, 7, "state", -1, "ready", now=7)
        r.store.finish(sid, now=8)
        d = Draft(app.key, Pattern("program", order, 0, "valid", "any"), (sid,))
        if i == 20:
            with pytest.raises(ValueError):
                r.publish(d, app, report(d), approved=True, now=11)
            assert len(r.catalog.rank(app.key, now=11)) == 20
            break
        r.publish(d, app, report(d), approved=True, now=11)
