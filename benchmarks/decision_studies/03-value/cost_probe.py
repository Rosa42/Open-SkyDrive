"""Separate diagnostic timings. Instrumentation is excluded from the frozen comparisons."""
from time import perf_counter_ns
from unittest.mock import patch

import study
import value
from challenge import FRESH, check, experiment, new_worlds
from develop import write_json


def measure():
    check()
    cfg = study.settings()[0]
    samples = {name: [] for name in ("thumbnail", "inspect_roi", "predict")}
    def timed(fn):
        values = samples[fn.__name__]
        def observe(*args):
            t = perf_counter_ns()
            result = fn(*args)
            values.append(perf_counter_ns()-t)
            return result
        return observe
    with (experiment(), patch.object(value, "thumbnail", timed(value.thumbnail)),
          patch.object(value, "inspect_roi", timed(value.inspect_roi)),
          patch.object(value, "predict", timed(value.predict))):
        for w, row in zip(new_worlds(), study.read_rows(), strict=True):
            tr = study.execute(w, value.B, cfg)
            assert [r.capture for r in tr.reviews] == row[value.B]["inspected"]
            assert (list(tr.send) if tr.send else None) == row[value.B]["send"]
    stats = {name: dict(group=value.B, scene="challenge", denominator=len(v), unit="µs per call",
                        **study.timing_summary([t/1000 for t in v]), wall_total_ms=round(sum(v)/1e6, 4))
             for name, v in samples.items()}
    print(stats)
    write_json(FRESH/"probe.json", stats)


if __name__ == "__main__":
    measure()
