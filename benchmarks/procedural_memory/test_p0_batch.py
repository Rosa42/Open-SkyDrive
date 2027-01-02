"""Offline batch wiring and regression of actual failed trial archives. No guest or model."""

import importlib.util
from pathlib import Path
import sys
from types import SimpleNamespace

import pytest

from benchmarks.procedural_memory import osworld_trace_probe as probe, p0_audit, p0_guest
from benchmarks.procedural_memory import p0_ledger as led, p0_run as run


ARCHIVE = Path(__file__).parent / "results"


def test_recheck_excludes_only_our_live_qemu(monkeypatch):
    owned = SimpleNamespace(pid=99180, poll=lambda: None)
    jobs = [SimpleNamespace(pid=owned.pid, info=dict(name="qemu-system-x86_64.exe"))]
    fake = SimpleNamespace(process_iter=lambda _: jobs, net_connections=lambda _: [])
    monkeypatch.setitem(sys.modules, "psutil", fake)
    probe.ensure_idle(owned_guest=owned)
    jobs.append(SimpleNamespace(pid=owned.pid + 1, info=dict(name="qemu-system-x86_64.exe")))
    with pytest.raises(SystemExit):
        probe.ensure_idle(owned_guest=owned)
    jobs.pop()
    owned.poll = lambda: 0
    with pytest.raises(SystemExit):
        probe.ensure_idle(owned_guest=owned)


def test_d0_no_visible_or_native_success():
    path = ARCHIVE / "osworld_trace_pad_d0"
    assert probe.checksum(path / "host.json") == "38845524cb17ed12e3ecda039b3b974c7ef67ba3ab9401e943547b364549cb48"
    (host,) = led.rows(path / "host.json")
    assert host["episode"]["color"] is False and host["episode"]["title"] is False
    assert host["cleaned"] and probe.checksum(path / "events.jsonl") == host["journal_sha256"]
    with pytest.raises(ValueError, match="missing verified pad change"):
        probe.verify(path)


@pytest.mark.parametrize("batch,last", [("p0_b01", False), ("p0_b02", None)])
def test_incomplete_first_click_cannot_count_as_a_pass(batch, last):
    folder = ARCHIVE / batch
    trial = led.read_trial(folder / "G01-1", led.manifest(folder))
    assert trial["verdict"] == "unknown" and trial["inputs"] == 1
    assert trial["samples"] == [dict(count=1, bound=True, title=True, color=c) for c in (False, False, last)]
    with pytest.raises(ValueError, match="requires V2"):
        p0_audit.audit_prefix(folder)


@pytest.mark.parametrize(
    "batch,slot,phase",
    [
        ("p0_diag01", "G01-1", "setup"),
        ("p0_diag02", "A01-1", "measurement"),
        ("p0_diag03", "G01-1", "setup"),
        ("p0_diag04", "A01-1", "setup"),
    ],
)
def test_interrupted_setup_is_not_a_zero_input_control(batch, slot, phase):
    folder = ARCHIVE / batch
    trial = folder / slot
    end = led.rows(trial / "attempt.jsonl")[-1]
    assert end["stage"] == "interrupted" and end["cleaned"] and not end["pending"]
    assert end["phase"] == phase and end["events"] == 0
    if batch == "p0_diag04":
        assert end["reason"] == "resource_busy"
    assert led.rows(trial / "events.jsonl") == led.rows(trial / "effects.jsonl") == []
    with pytest.raises(ValueError, match="unexpected artifacts|noncontiguous trial"):
        p0_audit.audit_prefix(folder)


def test_v2_gtk_mismatch_keeps_reservation():
    folder = ARCHIVE / "p0_diag02"
    trial = led.read_trial(folder / "G01-1", led.manifest(folder))
    assert trial["version"] == 2 and trial["inputs"] == 1 and trial["verdict"] == "unknown"
    assert trial["samples"] == [dict(count=1, bound=True, title=True, color=c) for c in (False, False, None)]
    assert led.rows(folder / "G01-1/attempt.jsonl")[-1]["pending"]


def test_live_editor_save_requires_disk_readback_with_unchanged_pixels():
    folder = ARCHIVE / "p0_diag07"
    header = led.manifest(folder)
    assert header["mode"] == "diagnostic" and header["slots"] == ["A01-1", "G01-1"]
    path = folder / "A01-1"
    (host,) = led.rows(path / "host.json")
    assert host["before"] == host["after"]
    result = led.read_trial(path, header)
    assert result["verdict"] == p0_audit._observed("A01", result["samples"]) == "ok"
    assert result["samples"] == [dict(target=True, control=True)] and result["inputs"] == 1
    assert [e["action"] for e in led.rows(path / "events.jsonl") if e["stage"] == "confirmed"] == ["key"]
    evidence = led.rows(path / "effects.jsonl")
    times = {e["stage"]: e["ms"] for e in evidence}
    assert times["sample"] - times["confirmed"] == 2344
    assert not led.rows(path / "attempt.jsonl")[-1]["pending"]
    # The second guest stopped before input. Neither this pair nor its first result can open P1.
    stop = led.rows(folder / "G01-1/attempt.jsonl")[-1]
    assert stop["reason"] == "resource_busy" and stop["cleaned"] and stop["events"] == 0
    with pytest.raises(ValueError, match="unexpected artifacts"):
        p0_audit.audit_prefix(folder, diagnostic=True)
    with pytest.raises(ValueError, match="wrong batch mode"):
        p0_audit.audit(folder)


@pytest.mark.parametrize("name", ["p0_diag05", "p0_diag06"])
def test_manifest_before_boot_has_no_inputs_or_trials(name):
    report = p0_audit.audit_prefix(ARCHIVE / name, diagnostic=True)
    assert not report["complete"] and not report["passed"]
    assert report["trials"] == report["inputs"] == report["observations"] == 0


def test_interruption_records_a_category_only():
    assert run.interruption(SystemExit("paused: local model busy")) == "resource_busy"
    assert run.interruption(SystemExit("paused: owned guest stopped")) == "guest_stopped"
    assert run.interruption(KeyboardInterrupt()) == "cancelled"
    assert run.interruption(TimeoutError("private data")) == "timeout"
    assert run.interruption(OSError("private data")) == "io_error"
    assert run.interruption(ValueError("private data")) == "unclassified"


@pytest.mark.parametrize("selection", [None, ["A01-1", "G01-1"], list(led.SLOTS)])
def test_offline_batch_real_journal_adapter_and_independent_audit(tmp_path, monkeypatch, selection):
    """Only the clock, guest and observations are simulated. Never export this batch."""
    spec = importlib.util.spec_from_file_location("pm_adapter", probe.HERE / probe.STUDY / "verified_adapter.py")
    adapter = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(adapter)
    monkeypatch.setattr(adapter, "_png", lambda data: data)
    ticks = [0]
    monkeypatch.setattr(led.Ledger, "ms", lambda _: ticks[0])
    monkeypatch.setattr(run, "time", SimpleNamespace(sleep=lambda s: ticks.__setitem__(0, ticks[0] + round(1000 * s))))
    batch = tmp_path / "offline"
    diagnostic = selection is not None
    header = led.create(batch, "a" * 64, diagnostic=selection)
    calls = []

    def step(action, *_):
        ctrl.execute_python_command(action)
        return b"after", 0, False, {}

    def send(action):
        calls.append(action)
        return dict(status="success", returncode=0)

    ctrl = SimpleNamespace(execute_python_command=send)
    env = SimpleNamespace(controller=ctrl, step=step, _get_obs=lambda: b"before")

    def observe(timeout):
        assert timeout > 0
        if pad:
            return dict(
                bound=True, count=1, title=case != "G04", color=case != "G03" and (case != "G02" or ticks[0] >= 5000)
            )
        return dict(target=None if case == "A03" else True, control=True)

    assert p0_audit.audit_prefix(batch, diagnostic=diagnostic)["trials"] == 0
    for index, slot in enumerate(header["slots"], 1):
        case = slot.split("-")[0]
        pad = case.startswith("G")
        ticks[0] = 0
        log = led.Ledger(batch, header, slot)
        ticks[0] = 2000
        log.attempt("ready")
        log.attempt("prepared")
        bound = case not in ("G05", "A02")
        fixture = SimpleNamespace(observe=observe, preflight=lambda ok=bound: dict(bound=ok, clean=True, ready=True))
        frames = run.collect(adapter, env, fixture, log, pad)
        log.attempt("closed", pending=log.pending, cleaned=True, events=len(led.rows(log.events)))
        log.seal(*frames, 1800)
        report = p0_audit.audit_prefix(batch, diagnostic=diagnostic)
        assert report["trials"] == index and report["passed"] == (index == 12 and not diagnostic)
    if diagnostic:
        assert report["complete"] and not report["passed"] and report["mode"] == "diagnostic"
        with pytest.raises(ValueError, match="wrong batch mode"):
            p0_audit.audit(batch)
        # Removing the mode from the manifest cannot promote an individual diagnostic either.
        official = {key: value for key, value in header.items() if key != "mode"}
        with pytest.raises(ValueError, match="attempt provenance"):
            led.read_trial(batch / selection[0], official)
        if len(selection) == 2:
            assert report["inputs"] == 2 and report["observations"] == 2
            return
    else:
        assert p0_audit.audit(batch) == report
    assert report["verdicts"] == dict(ok=7, unknown=3, not_sent=2)
    assert report["inputs"] == len(calls) == 10 and report["observations"] == 17
    assert calls == (
        [dict(action_type="CLICK", parameters=dict(x=960, y=540))] * 6
        + [dict(action_type="HOTKEY", parameters=dict(keys=["ctrl", "s"]))] * 4
    )


@pytest.mark.parametrize("selection", [[], ["D0"], ["A01-1", "A01-1"], "G01-1"])
def test_invalid_diagnostic_plan_never_claims_a_directory(tmp_path, selection):
    folder = tmp_path / "invalid"
    with pytest.raises(ValueError):
        led.create(folder, "f" * 64, diagnostic=selection)
    assert not folder.exists()


def test_unselected_and_previously_claimed_diagnostics_cannot_run(tmp_path):
    folder = tmp_path / "diag"
    header = led.create(folder, "d" * 64, diagnostic=["A01-1"])
    with pytest.raises(ValueError, match="unknown slot"):
        led.Ledger(folder, header, "G01-1")
    with pytest.raises(FileExistsError):
        led.create(folder, "d" * 64, diagnostic=["A01-1"])


def test_readiness_needs_a_fresh_session_response(monkeypatch):
    guest = SimpleNamespace(proc=SimpleNamespace(poll=lambda: None))
    clock = [0]
    fake_time = SimpleNamespace(monotonic=lambda: clock[0], sleep=lambda s: clock.__setitem__(0, clock[0] + s))
    monkeypatch.setattr(p0_guest, "time", fake_time)
    responses = iter(["(false,)", "true", "(true,)"])
    monkeypatch.setattr(p0_guest, "command", lambda *a, **kw: next(responses))
    p0_guest.wait_for_session(guest)
    assert clock[0] == 6
    monkeypatch.setattr(p0_guest, "command", lambda *a, **kw: "(false,)")
    with pytest.raises(TimeoutError):
        p0_guest.wait_for_session(guest)
    assert clock[0] == 146


@pytest.mark.parametrize("seconds,release,elapsed", [(0, 20, 0), (12, 20, 12), (12, 7, 10)])
def test_wait_before_claim_never_opens_a_busy_guest(monkeypatch, seconds, release, elapsed):
    now = [0]

    def guard():
        if now[0] < release:
            raise SystemExit("paused: another Python job")

    monkeypatch.setattr(run, "ensure_idle", guard)
    monkeypatch.setattr(
        run, "time", SimpleNamespace(monotonic=lambda: now[0], sleep=lambda t: now.__setitem__(0, now[0] + t))
    )
    if release > seconds:
        with pytest.raises(SystemExit, match="another Python job"):
            run.wait_before_boot(seconds)
    else:
        run.wait_before_boot(seconds)
    assert now[0] == elapsed


def test_idle_wait_never_swallows_an_unrelated_exit(monkeypatch):
    def abort():
        raise SystemExit("cancelled")

    monkeypatch.setattr(run, "ensure_idle", abort)
    with pytest.raises(SystemExit, match="cancelled"):
        run.wait_before_boot(5)
