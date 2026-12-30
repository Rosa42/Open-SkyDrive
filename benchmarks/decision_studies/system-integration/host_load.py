"""Out-of-process counters only. No screenshots, program names, or outputs reach the policy."""

from __future__ import annotations

import argparse
import json
from math import isfinite
from pathlib import Path
import time

import psutil


_PLANNER = Path(__file__).resolve().parents[3] / ".tools" / "llama-cpp" / "llama-server.exe"


def _mib(info, field):
    amount = getattr(info, field, None)
    return round(amount / 2**20) if type(amount) is int and amount >= 0 else None


def _valid_birth(stamp):
    return type(stamp) in (int, float) and isfinite(stamp) and stamp > 0


class _Planner:
    """Wait for one owned child, then pin its identity. Never follow replacements."""

    def __init__(self, worker):
        self.parent = worker.pid, worker.create_time()
        self.bound = None
        self.lost = False

    def parent_current(self):
        # psutil caches creation time, executable and Windows parent PID on the object.
        if not _valid_birth(self.parent[1]):
            return False
        process = psutil.Process(self.parent[0])
        return (process.pid, process.create_time()) == self.parent

    def _identity(self, child):
        parent_pid, start = self.parent
        if child.pid == parent_pid or child.ppid() != parent_pid:
            return None
        born = child.create_time()
        if not _valid_birth(born) or born < start:
            return None
        if Path(child.exe() or "") == _PLANNER:
            return child.pid, born
        return None

    def sample(self, worker):
        if self.lost:
            return None
        try:
            if self.bound is None:
                matches = [key for p in worker.children(recursive=False) if (key := self._identity(p))]
                if not matches:
                    return None
                if len(matches) != 1:
                    self.lost = True
                    return None
                self.bound = matches[0]
            pid = self.bound[0]
            child = psutil.Process(pid)
            if self._identity(child) == self.bound:
                info = child.memory_info()
                if self._identity(psutil.Process(pid)) == self.bound:
                    return info
        except (psutil.Error, OSError):
            pass
        self.lost = True
        return None


def measure(pid, destination, every=10.0, *, own_planner=False):
    try:
        worker = psutil.Process(pid)
        if worker.pid != pid:
            return
        planner = _Planner(worker) if own_planner else None
        psutil.cpu_percent()
        worker.cpu_percent()
    except (psutil.Error, OSError):
        return
    with destination.open("x", encoding="utf-8") as log:
        while True:
            try:
                if not worker.is_running() or (planner and not planner.parent_current()):
                    break
                cpu = psutil.cpu_freq()
                mem = psutil.virtual_memory()
                try:
                    info = worker.memory_info()
                except psutil.AccessDenied:
                    info = None
                sample = dict(
                    at_ms=round(time.perf_counter() * 1000, 2),
                    available_mib=round(mem.available / 2**20),
                    frequency_mhz=cpu.current if cpu else None,
                    cpu_total_pct=psutil.cpu_percent(),
                    worker_cores=round(worker.cpu_percent() / 100, 3),
                    worker_rss_mib=_mib(info, "rss"),
                )
                if planner:
                    child = planner.sample(worker)
                    if not planner.parent_current():
                        break
                    sample.update(
                        worker_private_mib=_mib(info, "private"),
                        planner_rss_mib=_mib(child, "rss"),
                        planner_private_mib=_mib(child, "private"),
                    )
                log.write(json.dumps(sample, allow_nan=False) + "\n")
                log.flush()
                worker.wait(timeout=every)
                break
            except psutil.TimeoutExpired:
                continue
            except (psutil.Error, OSError):
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("destination", type=Path)
    parser.add_argument("--own-planner", action="store_true", help="Measure only the worker's own project planner.")
    arguments = parser.parse_args()
    measure(arguments.pid, arguments.destination, own_planner=arguments.own_planner)
