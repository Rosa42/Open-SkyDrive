"""No guest required. Exercise the same adapter, durable journals and recovery gates."""

from hashlib import sha256
import importlib.util
from types import SimpleNamespace

import pytest

from benchmarks.procedural_memory import p0_ledger as led, p0_run as run
from benchmarks.procedural_memory.osworld_trace_probe import HERE, STUDY


@pytest.fixture
def setup(tmp_path, monkeypatch):
    spec = importlib.util.spec_from_file_location("pm_adapter", HERE / STUDY / "verified_adapter.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    monkeypatch.setattr(module, "_png", lambda data: data)
    clock = [0]
    monkeypatch.setattr(led.Ledger, "ms", lambda _: clock[0])
    monkeypatch.setattr(run, "time", SimpleNamespace(sleep=lambda seconds: clock.__setitem__(
        0, clock[0] + round(1000 * seconds))))
    root = tmp_path / "batch"
    header = led.create(root, "f" * 64)
    book = led.Ledger(root, header, "G01-1")
    clock[0] += 2000
    book.attempt("ready")
    book.attempt("prepared")
    calls = []

    def command(_):
        assert [e["stage"] for e in led.rows(book.effects)][-2:] == ["reserved", "recheck"]
        assert led.rows(book.events)[-1]["stage"] == "dispatching"
        calls.append("one")
        return {"status": "success", "returncode": 0}

    ctrl = SimpleNamespace(execute_python_command=command)

    def step(*_):
        ctrl.execute_python_command(None)
        return b"after", 0, False, {}

    env = SimpleNamespace(controller=ctrl, step=step, _get_obs=lambda: b"before")
    fixture = SimpleNamespace(preflight=lambda: dict(clean=True, bound=True, ready=True),
                              observe=lambda timeout: dict(bound=True, count=1, color=True, title=True))

    def measure():
        frames = run.collect(module, env, fixture, book, True)
        book.attempt("closed", pending=book.pending, cleaned=True, events=len(led.rows(book.events)))
        book.seal(*frames, 1000)
        return led.read_trial(book.path, header)

    return book, header, calls, measure, fixture, ctrl


def test_durable_roundtrip(setup):
    book, header, calls, measure, fixture, _ = setup
    assert measure()["verdict"] == "ok" and calls == ["one"] and not book.pending
    assert led.read_trial(book.path, header)["elapsed_ms"] == 4000


@pytest.mark.parametrize("failure", ["stale", "late", "reordered", "splice", "duplicate", "lost", "cleanup", "forged"])
def test_reject_resealed_counterexamples(setup, failure):
    book, header, _, measure, _, _ = setup
    measure()
    files = {name: led.rows(book.path / name) for name in ["effects.jsonl", "events.jsonl", "attempt.jsonl"]}
    effects = files["effects.jsonl"]
    if failure == "stale":
        effects[-2]["begin"] = 0
    elif failure == "late":
        effects[-2]["begin"] = effects[-2]["ms"] = effects[-1]["ms"] = files["attempt.jsonl"][-1]["ms"] = 11000
    elif failure == "reordered":
        effects[1], effects[2] = effects[2], effects[1]
    elif failure == "splice":
        effects[-2]["binding"] = "f" * 32
    elif failure == "duplicate":
        files["events.jsonl"].insert(1, files["events.jsonl"][1])
    elif failure == "lost":
        files["events.jsonl"].pop()
    elif failure == "cleanup":
        files["attempt.jsonl"][-1]["cleaned"] = False
    else:
        effects[-2]["values"]["title"] = False
    host = book.path / "host.json"
    result, = led.rows(host)
    for name, records in files.items():
        data = b"".join(map(led.line, records))
        (book.path / name).write_bytes(data)
        result["files"][name] = sha256(data).hexdigest()
    host.write_bytes(led.line(result))
    with pytest.raises(ValueError):
        led.read_trial(book.path, header)


def test_lost_ack_does_not_replay(setup):
    book, header, calls, measure, _, ctrl = setup
    send = ctrl.execute_python_command
    ctrl.execute_python_command = lambda arg: send(arg) and None
    with pytest.raises(RuntimeError):
        measure()
    assert calls == ["one"] and book.pending and led.rows(book.events)[-1]["stage"] == "pending"
    with pytest.raises(FileExistsError):
        led.Ledger(book.path.parent, header, "G01-1")
    with pytest.raises(ValueError):
        book.reserve()


def test_no_send_on_journal_error(setup, monkeypatch):
    book, _, calls, measure, _, _ = setup
    original = led.append

    def fail(path, row):
        if row["stage"] == "reserved":
            raise OSError
        original(path, row)

    monkeypatch.setattr(led, "append", fail)
    with pytest.raises(OSError):
        measure()
    assert not calls and not (book.path / "host.json").exists()


def test_unresolved_requires_three_observations(setup):
    book, _, calls, measure, fixture, _ = setup
    budgets = []

    def partial(timeout):
        budgets.append(timeout)
        return dict(bound=True, count=1, title=False, color=True)

    fixture.observe = partial
    result = measure()
    assert budgets == [7.95, 5.95, 1.95]
    assert len(calls) == 1 and book.pending
    assert result["verdict"] == "unknown" and len(result["samples"]) == 3


def test_preflight_interlock(setup):
    book, _, calls, measure, fixture, _ = setup
    fixture.preflight = lambda: dict(clean=True, ready=True, bound=False)
    assert measure()["verdict"] == "not_sent"
    assert calls == [] and led.rows(book.events) == [] and not book.pending


@pytest.mark.parametrize("changed", ["bound", "ready", "clean"])
def test_recheck_after_reservation_blocks_transport(setup, changed):
    book, _, calls, measure, fixture, _ = setup
    check = dict(clean=True, ready=True, bound=True)
    checks = iter([check, {**check, changed: False}])
    fixture.preflight = lambda: next(checks)
    with pytest.raises(ValueError, match="binding changed"):
        measure()
    assert not calls and book.pending
    assert led.rows(book.events)[-1]["stage"] == "not_sent"
    assert led.rows(book.effects)[-1]["facts"][changed] is False
    assert not (book.path / "host.json").exists()


def test_ack_clock_includes_journal_time(setup, monkeypatch):
    book, _, _, measure, _, _ = setup
    append = led.append

    def slow_write(path, row):
        if path == book.events and row["stage"] == "confirmed":
            run.time.sleep(1.5)
        append(path, row)

    monkeypatch.setattr(led, "append", slow_write)
    assert measure()["elapsed_ms"] == 4000
    assert [e["ms"] for e in led.rows(book.effects) if e["stage"] == "confirmed"] == [2000]
