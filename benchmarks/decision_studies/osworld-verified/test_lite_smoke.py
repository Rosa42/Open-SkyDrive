from types import SimpleNamespace

import pytest

from lite_smoke import run_plan


class Desktop:
    def __init__(self, error=False):
        self.error = error
        self.calls = []

    def evaluate(self, name, calibrated, steps, decide):
        assert calibrated is True
        assert steps == 8
        self.calls.append(decide)
        return dict(id=name, reward=None if self.error else 1, episodes=[],
                    status="unknown" if self.error else "scored")

    @staticmethod
    def aggregate(rows):
        return dict(scored=sum(r["status"] == "scored" for r in rows))


def test_keep_all_tasks_with_a_private_policy_per_run():
    desktop = Desktop()
    out = []
    report, records = run_plan(desktop, ["x", "y"], 8, object, SimpleNamespace(append=out.append))
    assert out == records and report["scored"] == 2
    assert desktop.calls[0] is not desktop.calls[1]


def test_lost_receipt_blocks_the_next_task():
    desktop = Desktop(error=True)
    out = []
    report, records = run_plan(desktop, ["x", "y"], 8, object, SimpleNamespace(append=out.append))
    assert len(out) == 1 and records[-1]["status"] == "not_started"
    assert report["scored"] == 0 and len(desktop.calls) == 1


def test_reject_duplicate_schedule():
    with pytest.raises(ValueError):
        run_plan(Desktop(), ["x", "x"], 8, object, None)
