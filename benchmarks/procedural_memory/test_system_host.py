"""A clean develop checkout supplies both halves of the P0 host. No VM or network."""

from hashlib import sha256
import json
from pathlib import Path
import shutil

import pytest

from benchmarks.procedural_memory import guest_signal, osworld_trace_probe as probe, p0_ledger


def test_develop_host_binds_the_pinned_inputs(monkeypatch):
    study = probe.HERE / probe.STUDY
    monkeypatch.syspath_prepend(str(study))
    import qemu_guest
    import verified_adapter
    import verified_schedule

    for module in (qemu_guest, verified_adapter, verified_schedule):
        assert Path(module.__file__).resolve().parent == study
    assert callable(verified_adapter._recorded_step)
    compile(guest_signal.START, "<isolated launch>", "exec")
    plan = json.loads(verified_schedule.SNAPSHOT.read_bytes())
    assert verified_schedule.REV == plan["revision"] == probe.UPSTREAM
    assert plan["full_sha256"] == verified_schedule.TASK_SHA
    assert plan["pilot"][0] == probe.TASK
    assert sha256("\n".join(plan["pilot"]).encode()).hexdigest() == plan["pilot_sha256"] == probe.SCHEDULE
    cmd = qemu_guest.command(study, (16501, 16502, 16503))
    net = cmd[cmd.index("-nic") + 1]
    assert "restrict=on" in net and net.count("hostfwd=tcp:127.0.0.1:") == 3
    assert "snapshot=on" in cmd[cmd.index("-drive") + 1]
    assert cmd[cmd.index("-display") + 1] == "none"


@pytest.mark.parametrize("relative", ["verified-schedule.json", "../osworld-perception/check_cards.py"])
def test_host_fingerprint_covers_schedule_and_card_reader(tmp_path, relative):
    study = probe.STUDY
    for name in (
        "verified-schedule.json",
        "verified_schedule.py",
        "qemu_guest.py",
        "../osworld-perception/check_cards.py",
    ):
        dest = (tmp_path / study / name).resolve()
        dest.parent.mkdir(parents=True, exist_ok=True)
        shutil.copyfile(probe.HERE / study / name, dest)
    assert p0_ledger.fingerprint(tmp_path) == p0_ledger.fingerprint(probe.HERE)
    (tmp_path / study / relative).resolve().write_bytes(b"changed")
    assert p0_ledger.fingerprint(tmp_path) != p0_ledger.fingerprint(probe.HERE)
