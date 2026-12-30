"""Only the controller owns approvals. The auxiliary worker never calls choose."""

from types import SimpleNamespace
from threading import Event
import pytest
from freefall.perception.decision_memory import DecisionMemory

MENU = {"apply": "Use the verified value", "wait": "Wait for evidence"}


class Fixture:
    def __init__(self, block=False):
        self.started, self.done = Event(), Event()
        self.called = []
        if not block:
            self.done.set()
        self.clock = 100
        self.mem = DecisionMemory(self.prepare, clock=lambda: self.clock, limit=2, ttl_ms=400)
        self.frame(1)

    def prepare(self, prompt, menu, *, cancelled):
        self.called.append((prompt, menu))
        self.started.set()
        assert self.done.wait(3)
        return True

    def frame(self, seq, *, ms=None, stream="A", epoch=1, revision=1, gap=0, ready=True, reset=False):
        self.clock = ms if ms is not None else seq * 100
        self.mem.advance(
            dict(stream=stream, epoch=epoch, seq=seq, ms=self.clock, expires_ms=self.clock + 70, reset=reset),
            SimpleNamespace(discontinuities=gap, revision=revision, ready=ready),
        )

    def note(self, key="item", value="42", version=1):
        return self.mem.observe("form", version, key, value)

    def close(self):
        self.done.set()
        self.mem.close()


def test_fact_keeps_original_capture_and_has_no_authorization():
    f = Fixture()
    try:
        token = f.note()
        f.frame(2, ready=False, revision=2)
        assert f.mem.recall("form", 1, "item") is token
        assert not f.mem.prepare(token, "A", MENU)
        f.frame(3, revision=3)
        assert token.captured_ms == 100
        assert not f.mem.prepare(token, "A", MENU)
        fresh = f.note()
        assert fresh is not token and fresh.captured_ms == 300
        assert f.mem.prepare(fresh, "A", MENU)
        f.frame(4, ms=701, revision=3)
        assert f.mem.recall("form", 1, "item") is None
    finally:
        f.close()


def test_unchanged_then_conflicting_in_same_batch_and_late_ocr():
    f = Fixture()
    try:
        f.frame(2)
        assert f.mem.anticipate("form", 1, "a", "b", "Apply", MENU, capture=(1, 100))
        token = f.mem.recall("form", 1, "a")
        assert token.captured_ms == 100 and token.until == 500
        f.frame(3)
        assert not f.mem.anticipate("form", 1, "a", "b", "Apply", MENU, capture=(1, 100))
        assert f.mem.recall("form", 1, "a") is token
        assert not f.mem.anticipate("form", 1, "a", "c", "Change", MENU, capture=(2, 200))
        assert f.mem.recall("form", 1, "a") is None
        assert not f.mem.observe("form", 1, "z", "8", capture=(4, 301))
        assert not f.mem.observe("form", 1, "z", "8", capture=(2, -200))
    finally:
        f.close()


@pytest.mark.parametrize("changes", [dict(stream="Z"), dict(epoch=2), dict(gap=1), dict(reset=True), dict(ms=99)])
def test_scope_or_order_change_drops_facts(changes):
    f = Fixture()
    try:
        token = f.note()
        f.frame(2, **changes)
        assert f.mem.recall("form", 1, "item") is None
        assert not f.mem.prepare(token, "A", MENU)
    finally:
        f.close()


def test_evidence_conflict_capacity_and_version():
    f = Fixture()
    try:
        old = f.note()
        assert f.note(value="99") is None and f.note() is None
        assert f.mem.recall("form", 1, "item") is None
        assert not f.mem.prepare(old, "A", MENU)
        f.frame(2)
        f.note("a")
        f.note("b")
        f.note("c")
        assert f.mem.recall("form", 1, "a") is None
        f.note("a", version=2)
        assert f.mem.recall("form", 1, "c") is None
        assert f.note("a", version=1) is None
    finally:
        f.close()


def test_only_current_identical_input_can_join_a_running_job():
    f = Fixture(block=True)
    normal = object()
    try:
        token = f.note()
        menu = dict(MENU)
        assert f.mem.prepare(token, "A", menu)
        menu.clear()
        assert f.started.wait(2)
        assert not f.mem.prepare(token, "B", MENU)
        f.frame(2)
        assert f.mem.route(normal, "form", 1, "item", "42", "A", MENU) is not normal
        assert f.called == [("A", MENU)]
        assert f.mem.route(normal, "form", 1, "item", "42", "A", MENU) is normal
    finally:
        f.close()


@pytest.mark.parametrize(
    "change", ["subject", "value", "version", "prompt", "order", "interrupt", "deadline", "conflict"]
)
def test_unrelated_or_stale_preparation_never_queues_a_real_decision(change):
    f = Fixture(block=True)
    try:
        token = f.note()
        assert f.mem.prepare(token, "A", MENU)
        assert f.started.wait(2)
        f.frame(2, revision=2 if change == "interrupt" else 1)
        if change == "deadline":
            f.clock += 71
        if change == "conflict":
            f.note(value="3")
        fallback = object()
        answer = f.mem.route(
            fallback,
            "form",
            2 if change == "version" else 1,
            "y" if change == "subject" else "item",
            "5" if change == "value" else "42",
            "B" if change == "prompt" else "A",
            dict(reversed(list(MENU.items()))) if change == "order" else MENU,
        )
        assert answer is fallback
    finally:
        f.close()
    assert not f.mem.recall("form", 1, "item")
    assert not f.mem.prepare(token, "A", MENU)


def test_model_failure_is_diagnostic_only():
    f = Fixture()
    try:

        def broken(*args, **kwargs):
            raise RuntimeError("sensitive command")

        f.mem.encoder = broken
        assert f.mem.prepare(f.note(), "A", MENU)
    finally:
        f.close()
    assert f.mem.stats["failed"] == 1
    assert "sensitive" not in str(f.mem.stats)
