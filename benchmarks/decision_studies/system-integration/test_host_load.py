"""All process and system counters are simulated. No executable is launched."""

from contextlib import nullcontext
from io import StringIO
import json
from pathlib import Path
import runpy
import sys
from types import SimpleNamespace

import pytest


SCRIPT = Path(__file__).with_name("host_load.py")
EXE = SCRIPT.resolve().parents[3] / ".tools" / "llama-cpp" / "llama-server.exe"
BASE = {"at_ms", "available_mib", "frequency_mhz", "cpu_total_pct", "worker_cores", "worker_rss_mib"}
EXTRA = {"worker_private_mib", "planner_rss_mib", "planner_private_mib"}
MIB = 2**20


class ProcessError(Exception):
    pass


class Gone(ProcessError):
    pass


class Denied(ProcessError):
    pass


class Timeout(ProcessError):
    pass


@pytest.fixture
def lab(monkeypatch):
    config = SimpleNamespace(
        lives={11: (1, 1, "worker"), 22: (11, 2, str(EXE))},
        children=[22],
        steps=[],
        reads=[],
        scans=0,
        info={11: SimpleNamespace(rss=11 * MIB, private=12 * MIB), 22: SimpleNamespace(rss=23 * MIB, private=24 * MIB)},
        on_read=lambda pid: None,
    )

    class Process:
        def __init__(self, pid):
            if pid not in config.lives:
                raise Gone("sensitive")
            self.pid = pid
            self.parent, self.birth, self.path = config.lives[pid]

        def is_running(self):
            return self.pid in config.lives and config.lives[self.pid][1] == self.birth

        def ppid(self):
            return self.parent

        def create_time(self):
            return self.birth

        def exe(self):
            if self.path is None:
                raise Denied("sensitive")
            return self.path

        def cpu_percent(self):
            assert self.pid == 11
            return 150

        def children(self, recursive=False):
            assert not recursive and self.pid == 11
            config.scans += 1
            return [Process(pid) for pid in config.children]

        def memory_info(self):
            config.reads.append(self.pid)
            config.on_read(self.pid)
            if self.pid not in config.info:
                raise Denied("sensitive")
            return config.info[self.pid]

        def wait(self, timeout):
            assert self.pid == 11 and timeout == 10.0
            if config.steps:
                config.steps.pop(0)()
                raise Timeout
            config.lives.pop(11, None)

    api = SimpleNamespace(
        Error=ProcessError,
        NoSuchProcess=Gone,
        AccessDenied=Denied,
        TimeoutExpired=Timeout,
        Process=Process,
        cpu_freq=lambda: SimpleNamespace(current=1000),
        cpu_percent=lambda: 30.0,
        virtual_memory=lambda: SimpleNamespace(available=1024 * MIB),
    )
    monkeypatch.setitem(sys.modules, "psutil", api)
    measure = runpy.run_path(str(SCRIPT))["measure"]

    def run(**kwargs):
        data = StringIO()

        def open_log(mode, encoding):
            assert mode == "x" and encoding == "utf-8"
            return nullcontext(data)

        measure(11, SimpleNamespace(open=open_log), **kwargs)
        rows = [json.loads(line) for line in data.getvalue().splitlines()]
        for row in rows:
            assert set(row) == (BASE | EXTRA if kwargs.get("own_planner") else BASE)
            assert all(v is None or type(v) in (int, float) for v in row.values())
        return rows

    config.run = run
    return config


def test_default_does_not_look_at_children(lab):
    [sample] = lab.run()
    assert sample["worker_rss_mib"] == 11 and sample["worker_cores"] == 1.5
    assert not lab.scans and lab.reads == [11]


def test_flag_and_no_global_fallback(lab, monkeypatch):
    # A server with the right file exists but is not an owned child.
    lab.children = []
    data = StringIO()

    def open_log(path, mode, encoding):
        assert path == Path("counters.jsonl") and mode == "x" and encoding == "utf-8"
        return nullcontext(data)

    monkeypatch.setattr(Path, "open", open_log)
    monkeypatch.setattr(sys, "argv", [str(SCRIPT), "11", "counters.jsonl", "--own-planner"])
    runpy.run_path(str(SCRIPT), run_name="__main__")
    sample = json.loads(data.getvalue())
    assert set(sample) == BASE | EXTRA
    assert sample["planner_rss_mib"] is sample["planner_private_mib"] is None
    assert lab.reads == [11]


def test_find_only_direct_exact_path_after_startup(lab):
    lab.lives[44] = 11, 2, str(EXE.with_name("other.exe"))
    lab.children = [44]
    lab.steps = [lambda: lab.children.append(22)]
    first, second = lab.run(own_planner=True)
    assert first["planner_rss_mib"] is first["planner_private_mib"] is None
    assert second["worker_private_mib"] == 12
    assert second["planner_rss_mib"] == 23 and second["planner_private_mib"] == 24
    assert lab.reads == [11, 11, 22]


@pytest.mark.parametrize(
    "identity",
    [
        (77, 2, str(EXE)),
        (11, 0.1, str(EXE)),
        (11, 2, str(EXE.parent.parent / EXE.name)),
        (11, 2, EXE.name),
        (11, 2, None),
        (11, None, str(EXE)),
        (11, float("nan"), str(EXE)),
    ],
)
def test_rejects_unverified_children_without_reading_their_memory(lab, identity):
    lab.lives[22] = identity
    [sample] = lab.run(own_planner=True)
    assert sample["planner_rss_mib"] is sample["planner_private_mib"] is None
    assert lab.reads == [11]


def test_two_candidates_are_ambiguous(lab):
    lab.lives[33] = lab.lives[22]
    lab.children.append(33)
    assert lab.run(own_planner=True)[0]["planner_rss_mib"] is None
    assert lab.reads == [11]


@pytest.mark.parametrize("changed", [(11, 5, str(EXE)), (77, 2, str(EXE)), (11, 2, "other")])
def test_child_identity_must_still_match_after_memory_read(lab, changed):
    lab.on_read = lambda pid: lab.lives.update({22: changed}) if pid == 22 else None
    [sample] = lab.run(own_planner=True)
    assert sample["planner_rss_mib"] is sample["planner_private_mib"] is None


def test_reused_worker_invalidates_in_progress_sample(lab):
    lab.on_read = lambda pid: lab.lives.update({11: (1, 3, "replacement")}) if pid == 22 else None
    assert not lab.run(own_planner=True)


def test_no_rebinding_after_exit(lab):
    def replace():
        lab.lives[33] = lab.lives.pop(22)
        lab.children = [33]

    lab.steps = [replace, lambda: None]
    rows = lab.run(own_planner=True)
    assert [row["planner_rss_mib"] for row in rows] == [23, None, None]
    assert 33 not in lab.reads


def test_same_pid_same_executable_different_birth_is_not_the_old_child(lab):
    lab.steps = [lambda: lab.lives.update({22: (11, 7, str(EXE))}), lambda: None]
    rows = lab.run(own_planner=True)
    assert [row["planner_rss_mib"] for row in rows] == [23, None, None]
    assert lab.scans == 1 and lab.reads.count(22) == 1


def test_missing_worker_at_start_exits_without_polling(lab):
    del lab.lives[11]
    assert not lab.run(own_planner=True)
    assert not lab.reads and not lab.scans


def test_unavailable_worker_memory_does_not_fake_zero(lab):
    del lab.info[11]
    [row] = lab.run(own_planner=True)
    assert row["worker_rss_mib"] is row["worker_private_mib"] is None
    assert row["planner_private_mib"] == 24


def test_missing_private_counter_has_no_fallback_to_virtual_size(lab):
    lab.info[11] = lab.info[22] = SimpleNamespace(rss=6 * MIB, vms=44 * MIB)
    [sample] = lab.run(own_planner=True)
    assert sample["worker_private_mib"] is sample["planner_private_mib"] is None
    assert sample["planner_rss_mib"] == 6


def test_denied_child_memory_does_not_lose_host_sample(lab):
    del lab.info[22]
    [sample] = lab.run(own_planner=True)
    assert sample["worker_rss_mib"] == 11 and sample["planner_rss_mib"] is None
