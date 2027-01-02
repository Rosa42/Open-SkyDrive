"""Offline controls for the zero-input display probe."""

import json
from pathlib import Path
from unittest.mock import Mock

import pytest

from benchmarks.procedural_memory import p0_audit, p0_ledger, p0_refresh as refresh


def test_repaint_only_never_registers_a_click():
    program = refresh.timer_window()
    compile(program, "<timer>", "exec")
    assert "button.connect(" not in program and "GLib.timeout_add(8000, flip)" in program
    assert "paint(0x34CD62FF if revision % 2 else 0x5841CEFF)" in program
    assert "pyautogui" not in program


@pytest.mark.parametrize("name", ["p0_display01", "p0_display02"])
def test_other_jobs_during_boot_do_not_produce_display_samples(name):
    path = Path(__file__).parent / "results" / name / "refresh.jsonl"
    start, conflict, stop = p0_ledger.rows(path)
    assert start["inputs"] == 0 and start["mode"] == "display_only"
    assert conflict == dict(stage="interrupted", conflict=True)
    assert stop["stage"] == "closed" and stop["cleaned"] and stop["boots"] == 1


@pytest.mark.parametrize("screen", [True, False, None])
def test_screen_never_derived_from_the_inner_views(monkeypatch, screen):
    report = dict(composed=True, revision=3, window="final", root="initial")
    read = Mock(return_value=json.dumps(report))
    monkeypatch.setattr(refresh, "command", read)
    monkeypatch.setattr(refresh.pad, "_pixels", lambda *args: screen)
    result = refresh.observe(None, "a" * 32)
    assert result == dict(screen={True: "final", False: "initial", None: "other"}[screen], **report)
    assert read.call_args.args[1] == ["cat", "/tmp/p0-pad-" + "a" * 32 + "/watch.json"]
    read.return_value = json.dumps(dict(report, extra="untrusted"))
    with pytest.raises(ValueError):
        refresh.observe(None, "a" * 32)


def test_real_click_has_three_visible_initial_readings_and_no_confirmation_of_effect():
    folder = Path(__file__).parent / "results/p0_diag08"
    result = p0_ledger.read_trial(folder / "G01-1", p0_ledger.manifest(folder))
    assert result["inputs"] == 1 and result["verdict"] == "unknown"
    assert result["samples"] == [dict(bound=True, color=False, count=1, title=True)] * 3
    assert p0_ledger.rows(folder / "G01-1/attempt.jsonl")[-1]["pending"]
    with pytest.raises(ValueError, match="missing or late"):
        p0_audit.audit_prefix(folder, diagnostic=True)
