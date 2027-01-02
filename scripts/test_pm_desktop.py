"""Desktop opt-in, tested without a display, Windows APIs, production data or model."""

from contextlib import nullcontext
from dataclasses import replace
import getpass
import json
import sys
from types import SimpleNamespace
from unittest.mock import Mock
import warnings

import pytest

from freefall import private_dir
from procedural_memory import desktop as cli
from procedural_memory.catalog import Entry
from procedural_memory.contract import Pattern, Profile, STATES
from procedural_memory.online import Decision, Outcome
from screen_control.core import Refused, Window


PROFILE = Profile(
    "sample.exe/form", "1" * 32, "validate", ("Alpha", "Beta"), ("Run",), {k: k.title() for k in STATES[:-1]}
)
TARGET = Window(412, 2, 3, "Form")
TASK, OBJ, PROGRAM, GUARD, SEMANTIC, RECOVERY, TRACE = [c * 32 for c in "2345678"]
PRIVATE = "synthetic-private-canary"
PATTERN = Pattern("program", (1, 0), 0, "valid", "any")
PLAN = Decision(PROFILE, "9" * 32, 7, PROGRAM, 3, PATTERN, (PROGRAM,), (GUARD,), (RECOVERY,), (SEMANTIC,))


@pytest.fixture
def app(tmp_path, monkeypatch):
    root = tmp_path / "memory"
    root.mkdir()
    for db in ("catalog.sqlite", "reviews.sqlite", "traces.sqlite"):
        (root / db).write_bytes(b"stub")
    data = tmp_path / "local"
    data.mkdir()
    profile = tmp_path / "approved.json"
    profile.write_text(json.dumps(PROFILE.as_dict()), encoding="utf-8")
    args = [
        "--directory",
        str(root),
        "--profile",
        str(profile),
        "--hwnd",
        hex(TARGET.hwnd),
        "--button",
        "0",
        "--task",
        TASK,
        "--object",
        OBJ,
    ]
    owner = cli.source._Owner(TARGET.hwnd, TARGET.pid, 4, TARGET.started)
    win = Mock()
    win.bind.return_value = TARGET
    monkeypatch.setattr(cli.native, "_windows", lambda: win)
    monkeypatch.setattr(cli.source._Owner, "bind", Mock(return_value=owner))
    monkeypatch.setattr(cli.source, "_desktop_active", Mock(return_value=True))

    def wait(profile, w, epoch, stop):
        return SimpleNamespace(
            profile=profile, binding=SimpleNamespace(window=w, owner=owner, epoch=epoch, profile_key=profile.key)
        )

    monkeypatch.setattr(cli.native, "wait_view", Mock(side_effect=wait))
    monkeypatch.setattr(cli, "foreground", Mock(side_effect=nullcontext))
    monkeypatch.setattr(cli, "DATA", data)
    monkeypatch.setattr(private_dir, "ensure_private_dir", Mock())
    monkeypatch.setattr(cli, "_interactive", lambda: True)
    monkeypatch.setattr(cli.getpass, "getpass", Mock(side_effect=[PRIVATE, "field-two", "RUN"]))
    monkeypatch.setattr("local_llama.ensure_server", lambda: pytest.fail("local inference"))
    planner = Mock()
    planner.plan.return_value = PLAN
    patterns = {
        PROGRAM: PATTERN,
        GUARD: Pattern("guard", (), 0, "valid", "checking"),
        SEMANTIC: Pattern("semantic", (1, 0), 0, "valid", "valid"),
        RECOVERY: Pattern("recovery", (), 0, "valid", "checking"),
    }
    planner.catalog.get.side_effect = lambda mid: Entry(
        mid, PROFILE.key, patterns[mid], ("a" * 32,), "active", 3 if mid == PROGRAM else 2, "b" * 32
    )
    planner.run.return_value = Outcome(TASK, "verified", "ok", None, True)
    monkeypatch.setattr(cli, "Planner", Mock(return_value=planner))
    return SimpleNamespace(root=root, data=data, args=args, planner=planner, win=win, profile=profile)


def result(capsys):
    out, err = capsys.readouterr()
    assert PRIVATE not in out + err
    return json.loads(out), err


@pytest.mark.parametrize("record", [False, True])
def test_scope_preview_and_hidden_profile_order(app, capsys, record):
    if record:
        app.args.append("--record")
        cli.getpass.getpass.side_effect = [PRIVATE, "field-two", "RECORD", "RUN"]
        app.planner.run.return_value = Outcome(TASK, "verified", "ok", TRACE, True)
    assert cli.main(app.args) == 0
    out, err = result(capsys)
    preview = json.loads(err.splitlines()[0])
    assert preview["app"] == PROFILE.scope and preview["app_version"] == PROFILE.version
    assert preview["task"] == TASK and preview["object"] == OBJ and preview["record"] is record
    assert preview["program"]["version"] == 3 and preview["program"]["mid"] == PROGRAM
    for kind, mid in (("rules", GUARD), ("recoveries", RECOVERY), ("semantics", SEMANTIC)):
        assert preview[kind][0]["mid"] == mid and preview[kind][0]["version"] == 2
    assert preview["rules"][0]["when"] == "checking"
    assert [s["label"] for s in preview["steps"]] == ["Beta", "Alpha", "Run"]
    assert preview["steps"][-1]["expect"] == "Ready"
    assert preview["slots"] == list(PROFILE.fields)
    assert "field-two" not in err
    assert out["status"] == "verified" and out["trace"] == (TRACE if record else None)
    cli.Planner.assert_called_once_with(app.root)
    app.planner.plan.assert_called_once_with(PROFILE, 0)
    app.planner.run.assert_called_once()
    p, values, view, w, epoch, journal, stop = app.planner.run.call_args.args
    assert p is PLAN and values == (PRIVATE, "field-two")
    assert view.binding.window == w == TARGET and epoch == view.binding.epoch
    assert stop.is_set()
    assert journal.path == app.data / "screen.sqlite3"
    assert app.planner.run.call_args.kwargs == dict(task=TASK, obj=OBJ, record=record, approved=True)
    assert app.win.bind.call_count >= 2
    assert private_dir.ensure_private_dir.call_count == 2
    cli.foreground.assert_called_once()
    for file in app.data.iterdir():
        assert PRIVATE.encode() not in file.read_bytes()


def test_fallback_does_not_claim_program_or_skip_rules(app, capsys):
    app.planner.plan.return_value = replace(
        PLAN, program=None, candidates=(), version=0, pattern=Pattern("program", (0, 1), 0, "none", "any")
    )
    assert cli.main(app.args) == 0
    preview = json.loads(result(capsys)[1].splitlines()[0])
    assert preview["program"] is None and preview["rules"][0]["mid"] == GUARD
    assert [s["label"] for s in preview["steps"]] == ["Alpha", "Beta", "Run"]


@pytest.mark.parametrize(
    "extra", [["--value", PRIVATE], ["--task", PRIVATE], ["--object", OBJ], ["--button", "0"], ["--rec"], ["--yes"]]
)
def test_bad_arguments_cannot_echo_input_or_override_scope(app, capsys, extra):
    assert cli.main(app.args + extra) == 2
    assert result(capsys)[0]["status"] == "invalid_arguments"
    cli.Planner.assert_not_called()
    cli.getpass.getpass.assert_not_called()


@pytest.mark.parametrize(
    "args,answers",
    [
        ([], [PRIVATE, "field-two", ""]),
        ([], [PRIVATE, "field-two", "yes"]),
        (["--record"], [PRIVATE, "field-two", "RUN"]),
        (["--record"], [PRIVATE, "field-two", "RECORD", ""]),
        ([], [EOFError(PRIVATE)]),
        ([], [KeyboardInterrupt()]),
        ([], ["password-456", "field-two", "RUN"]),
    ],
)
def test_cancellation_or_sensitive_value_never_opens_action_journal(app, capsys, args, answers):
    cli.getpass.getpass.side_effect = answers
    assert cli.main(app.args + args) != 0
    assert result(capsys)[0]["status"] in ("cancelled", "refused")
    app.planner.run.assert_not_called()
    cli.native.wait_view.assert_not_called()
    assert not list(app.data.iterdir())


@pytest.mark.parametrize(
    "fault",
    [
        "not_interactive",
        "locked",
        "wrong_birth",
        "private_warning",
        "private_error",
        "wrong_version",
        "bind_changed",
        "view_changed",
        "focus_missing",
        "busy",
        "field_noecho_unavailable",
        "stale_approval",
    ],
)
def test_all_preflight_failures_block_without_leaks(app, capsys, monkeypatch, fault):
    if fault == "not_interactive":
        monkeypatch.setattr(cli, "_interactive", lambda: False)
    elif fault == "locked":
        cli.source._desktop_active.return_value = False
    elif fault == "wrong_birth":
        app.win.bind.return_value = replace(TARGET, started=4)
    elif fault == "private_warning":
        private_dir.ensure_private_dir.side_effect = lambda *_: print(PRIVATE, file=sys.stderr)
    elif fault == "private_error":
        private_dir.ensure_private_dir.side_effect = PermissionError(PRIVATE)
    elif fault == "wrong_version":
        cli.source._Owner.bind.side_effect = ValueError(PRIVATE)
    elif fault == "bind_changed":
        app.win.bind.side_effect = [TARGET, replace(TARGET, pid=8)]
    elif fault == "view_changed":
        original = cli.native.wait_view.side_effect

        def changed(*args):
            view = original(*args)
            view.binding.owner = replace(view.binding.owner, tid=11)
            return view

        cli.native.wait_view.side_effect = changed
    elif fault == "focus_missing":
        cli.native.wait_view.side_effect = Refused(PRIVATE)
    elif fault == "busy":
        cli.foreground.side_effect = Refused(PRIVATE)
    elif fault == "field_noecho_unavailable":

        def no_echo(*args, **kwargs):
            warnings.warn(PRIVATE, getpass.GetPassWarning, stacklevel=2)
            pytest.fail("echo fallback")

        cli.getpass.getpass.side_effect = no_echo
    elif fault == "stale_approval":
        app.planner.catalog.get.side_effect = ValueError(PRIVATE)
    assert cli.main(app.args) == 1
    assert result(capsys)[0]["status"] == "refused"
    app.planner.run.assert_not_called()
    if fault in {
        "not_interactive",
        "locked",
        "wrong_birth",
        "private_warning",
        "private_error",
        "wrong_version",
        "stale_approval",
    }:
        cli.getpass.getpass.assert_not_called()


@pytest.mark.parametrize("err", [KeyboardInterrupt(), OSError(PRIVATE), Refused(PRIVATE)])
def test_after_start_ambiguous_outcome_requires_review(app, capsys, err):
    app.planner.run.side_effect = err
    assert cli.main(app.args) != 0
    out, _ = result(capsys)
    assert out["status"] == "unknown" and out["task"] == TASK
    app.planner.run.assert_called_once()
    assert app.planner.run.call_args.args[-1].is_set()


def test_unknown_is_not_success(app, capsys):
    app.planner.run.return_value = Outcome(TASK, "unknown", "invalid", None, False)
    assert cli.main(app.args) != 0
    assert result(capsys)[0]["status"] == "unknown"


@pytest.mark.parametrize(
    "bad",
    [
        Outcome(TASK, "verified", PRIVATE, None, True),
        Outcome(OBJ, "verified", "ok", None, True),
        Outcome(TASK, "verified", "ok", PRIVATE, True),
        Outcome(TASK, "verified", "ok", TRACE, True),
    ],
)
def test_invalid_or_unapproved_receipt_never_echoes_input(app, capsys, bad):
    app.planner.run.return_value = bad
    assert cli.main(app.args) != 0
    assert result(capsys)[0]["status"] == "unknown"


def test_unsupported_domain_rejected_before_collecting_values(app, capsys):
    app.profile.write_text(json.dumps(replace(PROFILE, scope="chrome.exe/form").as_dict()), encoding="utf-8")
    assert cli.main(app.args) != 0
    assert result(capsys)[0]["status"] == "refused"
    cli.getpass.getpass.assert_not_called()


def test_integration_with_real_planner_journal_and_guarded_controller(app, capsys, monkeypatch, tmp_path):
    from time import monotonic, time_ns
    from uuid import uuid4

    from procedural_memory.online import Planner, guarded_prepare
    from procedural_memory.release import Release, Proof, Trial
    from screen_control.core import Journal, execute, Frame
    from screen_control.scene import Snapshot, Element

    root = tmp_path / "live-plan"
    root.mkdir()
    app.args[1] = str(root)
    release = Release(root)

    def now():
        return time_ns() // 1_000_000

    store = release.store
    sid = store.start(PROFILE, "demo", consent=True, now=now())
    sequence = [
        ("edit", 1, "idle"),
        ("edit", 0, "idle"),
        ("state", -1, "valid"),
        ("invoke", 0, "valid"),
        ("state", -1, "ready"),
    ]
    for i, e in enumerate(sequence, 1):
        store.append(sid, i, *e, now=now(), actor="app" if e[0] == "state" else "user")
    store.finish(sid, now=now())
    draft = next(d for d in release.drafts(now=now()) if d.pattern == PATTERN)
    trials = [("valid", "invoke", "ready", 1), ("valid", "wait", "valid", 0), ("checking", "wait", "valid", 0)]
    proof = Proof.for_draft(draft, now=now(), trials=tuple(Trial(uuid4().hex, *t) for t in trials))
    mid = release.publish(draft, PROFILE, proof, approved=True, now=now())

    # Only native UI, consent input and data locations are replaced.
    monkeypatch.setattr(cli, "Planner", Planner)
    view_factory = cli.native.wait_view.side_effect
    fields = ["", ""]
    writes = []
    state = "idle"

    def verify(values, *, expected=None):
        assert expected is None or state == expected
        assert all(fields[i] == value for i, value in values)

    def view(profile, w, epoch, stop):
        v = view_factory(profile, w, epoch, stop)
        seq = 0
        last = 0.0

        def read(stop, **kw):
            nonlocal seq, last
            # Python 3.12 on Windows has a 15.625 ms monotonic tick.
            while monotonic() <= max(last, kw.get("after", 0)):
                assert not stop.wait(0.002)
            seq += 1
            last = monotonic()
            frame = Frame(w, (0, 0, 470, 400), epoch, seq, last, None)
            items = (
                Element("Alpha", "edit", (0, 0, 200, 30), (11,)),
                Element("Beta", "edit", (0, 40, 200, 70), (12,)),
                Element("Run", "button", (0, 90, 100, 120), (13,)),
                Element(profile.states[state], "text", (0, 150, 180, 170), (14,)),
            )
            return Snapshot(frame, items, True, False, uia_capture=(frame.seq, frame.taken))

        v.read = read
        v.verify = verify
        return v

    def dispatch(path, req, frame, epoch, focus, stop):
        def check(profile, w, binding, values, expected):
            assert profile == PROFILE and w == TARGET and binding.window == w and state == expected
            verify(values)

        def send():
            nonlocal state
            writes.append(req.label)
            if req.kind == "set":
                fields[PROFILE.fields.index(req.label)] = req.text
                if all(fields):
                    state = "valid"
            else:
                assert req.kind == "invoke" and state == "valid"
                state = "ready"

        def prepare():
            confirmed = (lambda: fields[PROFILE.fields.index(req.label)] == req.text) if req.kind == "set" else None
            return "P0", lambda: None, send, confirmed

        return execute(
            req, Journal(path), lambda: guarded_prepare(req, frame, prepare, check, stopped=stop.is_set), stop.is_set
        )

    cli.native.wait_view.side_effect = view
    monkeypatch.setattr("screen_control.loop.dispatch", dispatch)
    cli.getpass.getpass.side_effect = [PRIVATE, "field-two", "RECORD", "RUN"]
    assert cli.main(app.args + ["--record"]) == 0
    out, err = result(capsys)
    assert json.loads(err.splitlines()[0])["program"]["mid"] == mid
    assert out["status"] == "verified" and out["recorded_feedback"] is True
    assert fields == [PRIVATE, "field-two"] and writes == ["Beta", "Alpha", "Run"]
    assert store.sessions()[-1].session == out["trace"]
    assert release.catalog.stats(mid, now=now())["success_count"] == 1
    for folder in (root, app.data):
        for file in folder.iterdir():
            assert PRIVATE.encode() not in file.read_bytes()


def test_late_hardlink_in_shared_journal_blocks_activation(app, monkeypatch, capsys):
    outside = app.root / "other"
    outside.write_bytes(b"private content")
    factory = cli.native.wait_view.side_effect

    def redirected(*args):
        (app.data / "screen.sqlite3-wal").hardlink_to(outside)
        return factory(*args)

    cli.native.wait_view.side_effect = redirected
    assert cli.main(app.args) == 1
    assert result(capsys)[0]["status"] == "refused"
    assert outside.read_bytes() == b"private content"
    app.planner.run.assert_not_called()


def test_wrong_library_location_not_repermissioned(app, capsys, tmp_path):
    folder = tmp_path / "wrong-library"
    folder.mkdir()
    app.args[1] = str(folder)
    assert cli.main(app.args) == 1
    assert result(capsys)[0]["status"] == "refused"
    private_dir.ensure_private_dir.assert_not_called()
    cli.Planner.assert_not_called()
