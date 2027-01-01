"""Black-box CLI tests with private temporary libraries and no desktop or models."""

import json
from itertools import count
import sys
from uuid import uuid4

import pytest

from procedural_memory import __main__ as cli
from procedural_memory.contract import Profile
from procedural_memory.effects import Effects
from procedural_memory.trace import RETENTION_MS, TraceStore

START = 1_700_000_000_000
PROFILE = Profile(
    "sample.exe/window",
    "v1",
    "run",
    ("Input",),
    ("Run",),
    {s: s.title() for s in ("idle", "checking", "valid", "invalid", "ready")},
)


@pytest.fixture
def root(tmp_path, monkeypatch):
    # Refuse desktop, recorder or cloud imports even while learning.
    for module in ("procedural_memory.desktop", "procedural_memory.windows_source", "openai", "torch"):
        monkeypatch.setitem(sys.modules, module, None)
    monkeypatch.setattr(cli, "_now", count(START + 100).__next__)
    return tmp_path / "private"


@pytest.fixture
def run(root, capsys):
    def invoke(*args, error=False):
        code = cli.main(["--directory", str(root), *map(str, args)])
        out, err = capsys.readouterr()
        if error:
            assert code != 0 and not out and err
            return err
        assert code == 0 and not err, err
        return json.loads(out)

    return invoke


def _demo(root, start=START):
    store = TraceStore(root / "traces.sqlite")
    sid = store.start(PROFILE, "demo", consent=True, now=start)
    for i, (kind, slot, state) in enumerate(
        [
            ("edit", 0, "idle"),
            ("state", -1, "checking"),
            ("state", -1, "valid"),
            ("invoke", 0, "valid"),
            ("state", -1, "ready"),
        ],
        1,
    ):
        store.append(sid, i, kind, slot, state, now=start + i)
    store.finish(sid, now=start + 6)
    return sid


@pytest.fixture
def candidate(root, run):
    assert run("sessions") == []
    sid = _demo(root)
    assert run("sessions")[0]["session"] == sid
    assert [e["state"] for e in run("events", sid)] == ["idle", "checking", "valid", "valid", "ready"]
    assert run("learn")["candidates"] == run("learn")["candidates"] == 2
    assert run("memories") == []
    draft = next(d for d in run("drafts") if d["pattern"]["kind"] == "program")
    assert draft["sources"] == [sid] and draft["profile"] == PROFILE.key
    return draft


def _review(root, draft):
    # Independent trial fixture. Production commands must never generate evidence.
    profile = root / "profile.json"
    proof = root / "proof.json"
    profile.write_text(json.dumps(PROFILE.as_dict()), encoding="utf-8")
    trials = [
        dict(run=uuid4().hex, before=before, action=action, after=after, effects=effects)
        for before, action, after, effects in (
            ("valid", "invoke", "ready", 1),
            ("valid", "wait", "valid", 0),
            ("checking", "wait", "valid", 0),
        )
    ]
    proof.write_text(
        json.dumps(
            dict(
                profile=draft["profile"],
                pattern=draft["pattern_id"],
                sources=draft["sources"],
                checked=cli._now(),
                trials=trials,
            )
        ),
        encoding="utf-8",
    )
    return ["--profile", profile, "--proof", proof, "--approve"]


def test_full_lifecycle(root, run, candidate):
    key = candidate["pattern_id"]
    evidence = _review(root, candidate)
    run("publish", "a" * 32, *evidence, error=True)
    assert run("memories") == []
    mid = run("publish", key, *evidence)["memory_id"]
    (entry,) = run("memories")
    assert entry["mid"] == mid and run("review", entry["validation"])["pattern"] == key
    assert run("preview", "--profile", evidence[1], "--turn", 1)["mid"] == mid
    stats = run("stats", mid)
    assert stats["use_count"] == 0 and stats["feedback_rate"] is None and stats["last_used_at"] is None
    assert stats["explanation"] and stats["created_at"] >= START
    run("disable", mid)
    assert run("stats", mid)["status"] == "sleeping"
    run("revalidate", mid, *evidence, error=True)
    run("revalidate", mid, *_review(root, candidate))
    assert run("stats", mid)["status"] == "active"
    replacement = run("publish", key, *_review(root, candidate), "--replace", mid)["memory_id"]
    assert run("stats", mid)["status"] == "superseded"
    assert run("rollback", replacement, "--approve")["memory_id"] == mid
    run("revoke", mid, "--confirmed")
    assert run("stats", mid)["status"] == "revoked"
    (sid,) = candidate["sources"]
    run("delete", sid, "--confirmed")
    assert run("memories") == run("sessions") == run("drafts") == []
    run("events", sid, error=True)


def test_no_approval_for_changed_sources(root, run, candidate):
    evidence = _review(root, candidate)
    _demo(root, START + 10)
    run("publish", candidate["pattern_id"], *evidence, error=True)
    assert run("memories") == []


@pytest.mark.parametrize("retain", [False, True])
def test_retention_is_separate_from_publication(root, run, candidate, monkeypatch, retain):
    evidence = _review(root, candidate)
    if retain:
        evidence.append("--retain")
    run("publish", candidate["pattern_id"], *evidence)
    monkeypatch.setattr(cli, "_now", lambda: START + RETENTION_MS + 1)
    run("learn")
    assert run("sessions") == []
    assert bool(run("memories")) is retain
    if retain:
        run("delete", candidate["sources"][0], "--confirmed")
        assert run("memories") == []


def test_untrusted_files_and_directory_errors_are_redacted(root, run, candidate, monkeypatch):
    evidence = _review(root, candidate)
    evidence[3].write_text("personal-value", encoding="utf-8")
    assert "personal-value" not in run("publish", candidate["pattern_id"], *evidence, error=True)
    assert run("memories") == []

    def refuse(directory, label):
        assert directory == root
        raise PermissionError("personal-value")

    monkeypatch.setattr("freefall.private_dir.ensure_private_dir", refuse)
    assert "personal-value" not in run("learn", error=True)


def test_feedback_needs_prior_use_and_is_idempotent(root, run, candidate):
    from procedural_memory.catalog import Catalog

    mid = run("publish", candidate["pattern_id"], *_review(root, candidate))["memory_id"]
    task = uuid4().hex
    run("feedback", mid, task, "up", error=True)
    Catalog(root / "catalog.sqlite", create=False).record(mid, task, "unknown", now=cli._now())
    assert run("feedback", mid, task, "up")["changed"]
    assert not run("feedback", mid, task, "up")["changed"]
    assert run("stats", mid)["feedback_rate"] == 1
    run("feedback", mid, task, "down")
    stats = run("stats", mid)
    assert stats["feedback_rate"] == 0 and stats["use_count"] == 1 and stats["verified_success_rate"] is None
    assert run("preview", "--profile", root / "profile.json") is None


def test_recent_and_reconcile_do_not_create_or_replay(root, run):
    task, obj, mid = (uuid4().hex for _ in range(3))
    run("recent", error=True)
    run("reconcile", task, "--confirmed", error=True)
    assert not list(root.iterdir())
    journal = Effects(root / "effects.sqlite")
    journal.begin(task, obj, PROFILE.key, mid, now=START)
    journal.note(task, "program", mid)
    journal.reserve(task, "invoke", 0)
    journal.finish(task, "unknown", reason="unverified")
    (recent,) = run("recent", "--limit", 1)
    assert recent["status"] == "unknown" and recent["notes"] == [dict(reason="program", memory=mid)]
    assert recent["effects"][0]["status"] == "pending"
    assert "reconcile" in recent["explanation"]
    run("reconcile", task, "--confirmed")
    assert run("recent")[0]["status"] == "reviewed"
    run("reconcile", task, "--confirmed", error=True)
    with pytest.raises(ValueError):
        journal.begin(task, obj, PROFILE.key, mid, now=START + 200)
    assert not (root / "catalog.sqlite").exists()


def test_symlinked_journals_are_refused(root, run, monkeypatch):
    # Simulate links without requiring Windows developer mode.
    run("recent", error=True)
    effects = root / "effects.sqlite"
    Effects(effects)
    links = (effects, root / "learner.sqlite")
    monkeypatch.setattr(type(root), "is_symlink", lambda p: p in links)
    run("recent", error=True)
    run("worker", "status", error=True)


def test_interrupt_allows_fresh_daemon(root, run, monkeypatch, capsys):
    def interrupt(_):
        raise KeyboardInterrupt

    monkeypatch.setattr(cli, "sleep", interrupt)
    for _ in range(2):
        assert cli.main(["--directory", str(root), "daemon"]) == 130
        assert json.loads(capsys.readouterr().out)["candidates"] == 0
        assert run("worker", "status")["state"] == "stopped"


@pytest.mark.parametrize(
    "args",
    [
        ("reconcile", "a" * 32),
        ("rollback", "a" * 32),
        ("delete", "a" * 32, "--confirm"),
        ("revoke", "a" * 32),
        ("publish", "a" * 32, "--profile", "p", "--proof", "q", "--app"),
        ("revalidate", "a" * 32, "--profile", "p", "--proof", "q"),
        ("daemon", "--interval", 0),
        ("feedback", "a" * 32, "b" * 32, "personal-value"),
        ("events", "personal-value"),
    ],
)
def test_reject_malformed_or_implicit_authority_before_creating_library(args, root, capsys):
    with pytest.raises(SystemExit) as err:
        cli.main(["--directory", str(root), *map(str, args)])
    assert err.value.code == 2 and not root.exists()
    assert "personal-value" not in capsys.readouterr().err


def test_daemon_control_is_cooperative_and_does_not_publish(root, run, monkeypatch, capsys):
    run("sessions")
    ticks = []

    def wait(_):
        ticks.append(len(ticks) + 1)
        if len(ticks) == 1:
            capsys.readouterr()
            run("worker", "pause")
            _demo(root)
        elif len(ticks) == 2:
            from procedural_memory.mining import Miner

            store = TraceStore(root / "traces.sqlite")
            assert not Miner(store).evidence(store.sessions()[0].session)
            capsys.readouterr()
            run("worker", "resume")
        elif len(ticks) == 3:
            capsys.readouterr()
            run("worker", "stop")
        else:
            pytest.fail("daemon ignored cancellation")

    monkeypatch.setattr(cli, "sleep", wait)
    assert cli.main(["--directory", str(root), "daemon", "--interval", "1"]) == 0
    capsys.readouterr()
    assert len(ticks) == 3
    from procedural_memory.mining import Miner

    store = TraceStore(root / "traces.sqlite")
    assert Miner(store).evidence(store.sessions()[0].session)
    assert run("worker", "status")["state"] == "stopped" and run("memories") == []
    run("worker", "resume", error=True)


@pytest.mark.parametrize("lost", ["traces.sqlite", "reviews.sqlite"])
def test_emergency_revoke_does_not_require_learner(root, run, candidate, lost):
    mid = run("publish", candidate["pattern_id"], *_review(root, candidate), "--retain")["memory_id"]
    (root / lost).unlink()
    assert run("memories")[0]["mid"] == mid
    assert run("disable", mid)["status"] == "sleeping"
    assert run("revoke", mid, "--confirmed")["status"] == "revoked"
    assert not (root / lost).exists()


@pytest.mark.parametrize("expired", [False, True])
def test_no_events_visible_after_retention_or_pending_erasure(root, run, candidate, monkeypatch, expired):
    sid = candidate["sources"][0]
    if expired:
        monkeypatch.setattr(cli, "_now", lambda: START + RETENTION_MS)
    else:

        def lost(*args):
            raise OSError

        monkeypatch.setattr(TraceStore, "delete", lost)
        run("delete", sid, "--confirmed", error=True)
    run("events", sid, error=True)
    assert not run("sessions")
