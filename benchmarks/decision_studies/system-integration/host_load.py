"""Out-of-process counters only. No screenshots, program names, or outputs reach the policy."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
import time

import psutil


def measure(pid, destination, every=10.0):
    worker = psutil.Process(pid)
    psutil.cpu_percent()
    worker.cpu_percent()
    with destination.open("x", encoding="utf-8") as log:
        while worker.is_running():
            try:
                cpu = psutil.cpu_freq()
                mem = psutil.virtual_memory()
                sample = dict(
                    at_ms=round(time.perf_counter() * 1000, 2),
                    available_mib=round(mem.available / 2**20),
                    frequency_mhz=cpu.current if cpu else None,
                    cpu_total_pct=psutil.cpu_percent(),
                    worker_cores=round(worker.cpu_percent() / 100, 3),
                    worker_rss_mib=round(worker.memory_info().rss / 2**20),
                )
                log.write(json.dumps(sample, allow_nan=False) + "\n")
                log.flush()
                worker.wait(timeout=every)
            except psutil.TimeoutExpired:
                continue
            except psutil.NoSuchProcess:
                break


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("pid", type=int)
    parser.add_argument("destination", type=Path)
    arguments = parser.parse_args()
    measure(arguments.pid, arguments.destination)
