"""Exercise the real adapter without capturing or injecting into the host desktop."""

from dataclasses import replace
import json
from threading import Event as Barrier
from time import monotonic, sleep

from PIL import Image
import pytest

from adaptive.broker import InferenceBroker
from adaptive.contracts import ActionReceipt, Event, Guidance
from adaptive.fixture import Operation
from adaptive.real_adapter import RealAdapter
from adaptive.runtime import Runtime
from screen_control import windows, worker
from screen_control.core import Frame, Journal, Refused, Result, Window
from screen_control.loop import Step
from screen_control.scene import Element, Snapshot

TYPE = Step("type", "PrivateLabel", "private value")
RUN = Step("invoke", "Run", expect="Ready")
LAUNCH = Step("invoke", "Launch", expect="Finished")
EDIT = Element(TYPE.label, "edit", (6, 6, 85, 28), (1, 3))
BUTTON = Element("Run", "button", (10, 40, 80, 60), (2, 4))
PAINT = Element("Launch", "text", (90, 38, 150, 62), source="ocr")
READY = Element("Ready", "text", (10, 69, 70, 88), (3, 5))


class Desktop:
    w = Window(100, 123, 567, "App")
    epoch = "test-epoch"
    rect = (30, 45, 190, 145)
    seq = 0
    uia = ocr = True
    foreground = True
    child = 31
    focused = writable = True
    value = ""
    effect = True
    result = None
    age = 0

    def __init__(self):
        self.items = (EDIT, BUTTON, PAINT)
        self.image = Image.new("RGB", (160, 100))
        self.calls = []
        self.entered = Barrier()
        self.release = Barrier()
        self.release.set()
        self.reads = []

    def check(self, w, **kwargs):
        if w != self.w or not self.foreground:
            raise Refused("window changed")

    def read(self, stop, *, after=0, need_ocr=False, timeout=5):
        self.seq += 1
        self.reads.append((after, need_ocr))
        frame = Frame(self.w, self.rect, self.epoch, self.seq, monotonic() - self.age, self.image.copy())
        stamp = frame.seq, frame.taken
        return Snapshot(frame, self.items, self.uia, self.ocr,
                        stamp if self.uia else None, stamp if self.ocr else None)

    def edit_matches(self, w, item, child, expected):
        return self.focused and self.writable and self.value == expected and child == self.child

    def dispatch(self, path, req, frame, epoch, focus, stop):
        self.calls.append(req)
        self.entered.set()
        assert self.release.wait(3)
        if stop.is_set():
            return Result("blocked", "local", "")
        if self.result == "exception":
            raise TimeoutError
        route = {"type": "P2", "set": "P0", "click": "P2", "invoke": "P1"}[req.kind]
        journal = Journal(path)
        journal.claim(req, route)
        if self.effect:
            if req.kind in {"type", "set"}:
                self.value = req.text
            else:
                label = "Finished" if req.kind == "click" else "Ready"
                self.items = (EDIT, BUTTON, PAINT, replace(READY, label=label))
        status = self.result or ("verified" if req.text else "sent")
        journal.finish(req.action_id, status, 0.01)
        return Result(status, route, "never trust this message")


@pytest.fixture
def desk(tmp_path, monkeypatch):
    d = Desktop()
    d.journal = Journal(tmp_path / "actions.sqlite")
    monkeypatch.setattr(windows, "check", d.check)

    def hit(w, pos):
        if pos == (d.rect[0] + PAINT.center[0], d.rect[1] + PAINT.center[1]) and d.child == 31:
            return w.hwnd
        return d.child

    monkeypatch.setattr(windows, "hit", hit)
    monkeypatch.setattr(worker, "dispatch", d.dispatch)
    monkeypatch.setattr("adaptive.real_adapter._edit_matches", d.edit_matches)
    yield d
    d.release.set()


def make(d, *steps):
    return RealAdapter(d.w, d, d.journal, steps or (TYPE,), approved=True)


def guide(adapter):
    return Guidance.model_validate({
        "kind": "REPLACE_SUFFIX", "anchor": "$end",
        "steps": tuple(dict(capability_id=k, verifier_id=v) for k, v in adapter.capabilities.items()),
    })


def start(a, **kwargs):
    rt = Runtime(None, a, **kwargs)
    rt.post(Event("goal", a.goal))
    rt.pump()
    rt.post(Event("guide", guide(a), rt.version))
    rt.pump()
    return rt


def complete(rt, a):
    end = monotonic() + 3
    while (receipt := a.complete(rt.inflight_id)) is None:
        assert monotonic() < end
        sleep(0.002)
    rt.post(Event("receipt", receipt))
    rt.pump()
    return receipt


@pytest.mark.parametrize("enabled", [False, True])
def test_real_contract_both_roles_and_three_independent_readbacks(desk, monkeypatch, enabled):
    if enabled:
        timed(desk, monkeypatch)
    requests = []

    def answer(req, timeout):
        requests.append(req)
        if req.role == "planner":
            return guide(a).model_dump_json()
        return '{"decision":"ACT","option_id":"act"}'

    adapter = RealAdapter(desk.w, desk, desk.journal, (TYPE, RUN, LAUNCH), approved=True, record_facts=enabled)
    with adapter as a, InferenceBroker(answer) as broker:
        rt = Runtime(broker, a)
        rt.post(Event("goal", a.goal))
        rt.request_plan().result(2)
        rt.pump()
        assert rt.suggestion and not desk.calls
        rt.post(Event("accept", version=rt.version))
        for i in range(3):
            if i:
                rt.post(Event("observe", a.change()))
            rt.tick().result(2)
            rt.pump()
            assert rt.inflight_id and len(rt.history) == i
            assert complete(rt, a).status == "ack"
            assert len(rt.history) == i + 1
        assert rt.status == "DONE"
        assert list(rt.ledger.values()) == ["verified"] * 3
        assert desk.journal.pending(desk.w) is None
        assert [r.kind for r in desk.calls] == ["type", "invoke", "click"]
        assert desk.calls[0].text == TYPE.text and desk.calls[0].runtime == EDIT.key
        assert desk.calls[1].runtime == BUTTON.key and desk.calls[2].point == PAINT.center
        assert any(ocr and after > 0 for after, ocr in desk.reads)
        assert a.fact_stats == ({"uia": 2, "ocr": 1, "direct": 3} if enabled else {})
        assert [r.role for r in requests] == ["planner", "executor", "executor", "executor"]
        for req in requests:
            wire = json.dumps([req.context, req.schema])
            for forbidden in (TYPE.label, TYPE.text, "bounds", "rect", "patch", "image", "CALL", "Launch"):
                assert forbidden not in wire
        desk.items = (EDIT, BUTTON)
        assert not a.goal_met(a.goal)
        assert TYPE.text.encode() not in desk.journal.path.read_bytes()


@pytest.mark.parametrize("step", [
    replace(TYPE, text=x) for x in ("", "x" * 257, "a\nb", "token", "转账", "sk-123", "密码")
] + [replace(TYPE, label="Password"), Step("key", "Input"), Step("invoke", "Run"),
     replace(RUN, expect="登录"), replace(RUN, text="extra")])
def test_invalid_confirmed_steps(desk, step):
    with pytest.raises(Refused):
        make(desk, step)
    assert not desk.calls and not desk.reads


def test_view_keeps_independent_sample_times_on_identical_pixels(desk, monkeypatch):
    from screen_control.scene import View

    older = desk.read(Barrier()).frame
    newer = desk.read(Barrier()).frame
    v = View(desk.w, desk.epoch)
    key = (desk.rect, b"same")
    v.latest = (key, newer)
    monkeypatch.setattr(v.ui, "call", lambda *a, **kw: (EDIT,))
    monkeypatch.setattr(v.ocr, "read", lambda image: [
        dict(text=PAINT.label, box=PAINT.box, confidence=0.98)
    ])
    for reader, frame in ((v._controls, newer), (v._words, older)):
        samples = iter(((key, frame), None))
        monkeypatch.setattr(v, "_next", lambda *args, samples=samples: next(samples))
        reader()
    snap = v.read(Barrier(), need_ocr=True, timeout=0.5)
    assert snap.items == (EDIT, PAINT)
    assert snap.uia_capture == (newer.seq, newer.taken)
    assert snap.ocr_capture == (older.seq, older.taken)
    # No timed evidence is inferred from legacy four-argument snapshots.
    legacy = Snapshot(newer, snap.items, True, True)
    assert legacy.ocr_capture is None and legacy.uia_capture is None
    assert snap == legacy


def timed(desk, monkeypatch, *, change=None):
    read = desk.read

    def stamped(*args, **kwargs):
        snap = read(*args, **kwargs)
        stamp = snap.frame.seq, snap.frame.taken
        snap = replace(snap, uia_capture=stamp, ocr_capture=stamp)
        return change(snap) if change else snap

    monkeypatch.setattr(desk, "read", stamped)


@pytest.mark.parametrize("step,origin", [(TYPE, "uia"), (LAUNCH, "ocr")])
def test_shadow_observations_never_refresh_on_observe_or_export_raw_data(desk, monkeypatch, step, origin):
    timed(desk, monkeypatch)
    with RealAdapter(desk.w, desk, desk.journal, (step,), approved=True, record_facts=True) as a:
        first = a.observe()
        assert a.observe() is first and len(desk.reads) == 1
        assert a.fact_stats == {"direct": 1, origin: 1}
        assert a.change().seq == 2
        assert a.fact_stats == {"direct": 2, origin: 2, "continued": 1}
        assert not desk.calls and len(desk.reads) == 2
        assert a.model_observation(first) == {"controls": ["control-1"], "seq": 1, "foreground": True}
        fact = next(iter(a._facts._memory._facts.values()))
        assert fact.value == (origin, "visible") and fact.subject == "control-1"
        assert fact.seq == fact.captured_seq == 2 and fact.captured_ms == a.snapshot.taken * 1000
        for value in (step.label, TYPE.text, first.controls[0].patch, str(desk.rect), str(EDIT.key), desk.epoch):
            assert value not in repr(fact) + repr(a.fact_stats)
        a.fact_stats.clear()
        assert a.fact_stats["direct"] == 2
        a.cancel()
        assert not a._facts._memory._facts
        a.change()
        assert not a._facts._memory._facts
    assert not a._facts._memory._facts


@pytest.mark.parametrize("fault", ["no_stamp", "late_uia", "cache", "wrong_seq", "future", "stale", "wrong_time"])
def test_old_evidence_is_not_a_second_read_or_a_new_permission(desk, monkeypatch, fault):
    if fault == "stale":
        # The source frame is genuinely newer than the request. Publication is late.
        monkeypatch.setattr("adaptive.observation_memory._milliseconds",
                            lambda: monotonic() * 1000 + (250 if desk.seq == 2 else 0))

    def alter(snap):
        n, t = snap.ocr_capture
        if n != 2:
            return snap
        if fault == "stale":
            return snap
        if fault == "late_uia":
            return replace(snap, uia_capture=(n - 1, t - 0.02))
        replacement = {
            "no_stamp": None, "wrong_seq": (n + 1, t), "cache": (n - 1, t - 0.02),
            "future": (n, t + 1), "wrong_time": (n, t - 0.01),
        }[fault]
        return replace(snap, ocr_capture=replacement)

    timed(desk, monkeypatch, change=alter)
    with RealAdapter(desk.w, desk, desk.journal, (LAUNCH,), approved=True, record_facts=True) as a:
        assert a.change().foreground
        assert a.change().foreground  # Keep the original adapter contract.
        assert not a._facts._memory._facts
        assert a.change().foreground
        assert a.fact_stats["unknown"] == 1 and a.fact_stats["direct"] == 2
        reason = {"late_uia": "uia_unaligned", "stale": "expired"}.get(fault, "ocr_unaligned")
        assert a.fact_stats[reason] == 1
        assert not a.fact_stats.get("continued") and not desk.calls


@pytest.mark.parametrize("mutation", ["patch", "bounds", "child", "key", "gap", "rect", "epoch",
                                      "foreground", "duplicate", "occluded", "pid", "rollback"])
def test_discontinuous_observations_do_not_become_continuations(desk, monkeypatch, mutation):
    timed(desk, monkeypatch)
    with RealAdapter(desk.w, desk, desk.journal, (TYPE,), approved=True, record_facts=True) as a:
        assert a.change().foreground
        if mutation == "patch":
            desk.image.putpixel(EDIT.center, (1, 2, 3))
        elif mutation == "bounds":
            desk.items = (replace(EDIT, box=(6, 6, 84, 28)),)
        elif mutation == "child":
            desk.child = 32
        elif mutation == "key":
            desk.items = (replace(EDIT, key=(2, 6)),)
        elif mutation == "gap":
            desk.seq += 1
        elif mutation == "rect":
            desk.rect = (31, 45, 191, 145)
        elif mutation == "epoch":
            desk.epoch = "new"
        elif mutation == "foreground":
            desk.foreground = False
        elif mutation == "duplicate":
            desk.items += (EDIT,)
        elif mutation == "occluded":
            desk.child = 0
        elif mutation == "pid":
            desk.w = replace(desk.w, pid=999)
        elif mutation == "rollback":
            desk.seq -= 1
        current = a.change()
        assert not a.fact_stats.get("continued")
        if not current.foreground:
            assert not a._facts._memory._facts and a.fact_stats["unknown"] == 1
            assert a.fact_stats["unbound"] == 1
        assert not desk.calls


@pytest.mark.parametrize("enabled", [False, True])
@pytest.mark.parametrize("effect", [True, False])
def test_shadow_never_supplies_a_receipt_or_prevents_a_legitimate_one(desk, monkeypatch, enabled, effect):
    timed(desk, monkeypatch)
    desk.effect = effect
    with RealAdapter(desk.w, desk, desk.journal, (TYPE,), approved=True, record_facts=enabled) as a:
        rt = start(a)
        assert (a._facts is not None) is enabled
        if enabled:
            assert a.fact_stats == {"direct": 1, "uia": 1}
        else:
            assert a.fact_stats == {}
        rt.tick(deterministic=True)
        assert rt.inflight_id
        if enabled:
            assert not a._facts._memory._facts
        assert complete(rt, a).status == "ack"
        assert len(desk.calls) == 1 and desk.calls[0].text == TYPE.text
        assert (rt.status == "DONE") is effect
        # Observe, two live permits, independent verification, then optional final readback.
        assert len(desk.reads) == (5 if effect else 4)
        assert not a.fact_stats.get("continued")


def test_shadow_error_has_no_effect_on_original_binding_or_dispatch(desk, monkeypatch):
    timed(desk, monkeypatch)
    with RealAdapter(desk.w, desk, desk.journal, (TYPE,), approved=True, record_facts=True) as a:
        def fail(*args, **kwargs):
            raise RuntimeError(TYPE.text)
        monkeypatch.setattr(a._facts._memory, "observe", fail)
        rt = start(a)
        assert a.fact_stats == {"error": 1} and not a._facts._memory._facts
        rt.tick(deterministic=True)
        complete(rt, a)
        assert rt.status == "DONE" and len(desk.calls) == 1


@pytest.mark.parametrize("enabled", [False, True])
def test_shadow_is_opt_in_at_the_isolated_fixture_entry(monkeypatch, enabled):
    import sys
    import smoke_adaptive_real as smoke

    seen = []
    monkeypatch.setattr(smoke, "desktop", lambda: {})
    monkeypatch.setattr(smoke, "ensure_dpi_aware", lambda: None)
    monkeypatch.setattr(smoke.multiprocessing, "set_executable", lambda path: None)
    monkeypatch.setattr(smoke, "live", lambda report, *, record_facts, require_direct:
                        seen.append((record_facts, require_direct)) or True)
    monkeypatch.setattr(sys, "argv", ["smoke", "--live-fixture"] + (["--record-facts"] if enabled else []))
    assert smoke.main() == 0
    assert seen == [(enabled, False)]


def test_no_approval_no_observation(desk):
    with pytest.raises(Refused):
        RealAdapter(desk.w, desk, desk.journal, (TYPE,))
    assert not desk.reads


@pytest.mark.parametrize("mode", ["off", "shadow", "direct"])
@pytest.mark.parametrize("fault", ["cached", "recovered", "expired", "changed", "missing", "future", "error"])
def test_direct_evidence_controls_executor_offer(desk, monkeypatch, mode, fault):
    # Keep the first observation resolvable and valid except for the source clock.
    desk.seq = 1
    strict = mode == "direct"
    if fault == "expired":
        monkeypatch.setattr("adaptive.observation_memory._milliseconds",
                            lambda: monotonic() * 1000 + (250 if desk.seq == 2 else 0))

    def alter(snap):
        seq, t = snap.uia_capture
        if fault in {"expired", "error"}:
            return snap
        if seq == 2 or fault == "cached":
            stamp = {"missing": None, "future": (seq + 1, t + 1)}.get(fault, (seq - 1, t - 0.1))
            return replace(snap, uia_capture=stamp)
        if seq == 3 and fault == "changed":
            desk.child += 1
        return snap

    timed(desk, monkeypatch, change=alter)
    requests = []

    def answer(req, timeout):
        requests.append(req)
        return '{"decision":"ACT","option_id":"act"}'

    with RealAdapter(desk.w, desk, desk.journal, (TYPE,), approved=True, record_facts=mode == "shadow",
                     require_direct=strict) as a, InferenceBroker(answer) as broker:
        if fault == "error" and a._facts:
            monkeypatch.setattr(a._facts, "record", lambda **kw: 1 / 0)
        rt = Runtime(broker, a)
        rt.post(Event("goal", a.goal))
        rt.pump()
        rt.post(Event("guide", guide(a), rt.version))
        reread = strict and fault in {"cached", "recovered", "changed", "expired"}
        assert len(desk.reads) == 1 + reread
        if strict and fault in {"cached", "recovered", "expired", "missing", "future"}:
            assert a.fact_stats["unknown"] == (2 if fault == "cached" else 1)
        rt.tick().result(2)
        rt.pump()
        offer = not strict or fault in {"recovered", "expired"}
        context = requests[0].context
        assert any(o["decision"] == "ACT" for o in context["options"]) == offer
        assert bool(context["observation"]["controls"]) == offer
        assert TYPE.text not in repr(context) and TYPE.label not in repr(context)
        if not offer or fault == "changed":
            assert not rt.ledger and not desk.calls and not rt.inflight_id
            assert rt.status == ("READY" if not offer else "BLOCKED")
            assert not desk.journal.pending(desk.w)
        else:
            complete(rt, a)
            assert rt.status == "DONE" and len(desk.calls) == 1
            assert [state for _, state in rt.transitions] == ["claimed", "sent", "verified"]
            assert len(desk.reads) == 5 + reread


def test_direct_evidence_no_replay_and_no_act_between_steps(desk, monkeypatch):
    def cache(snap):
        seq, taken = snap.ocr_capture
        if seq == 2:
            return replace(snap, ocr_capture=(seq - 1, taken - 0.1))
        return snap

    timed(desk, monkeypatch, change=cache)
    desk.seq = 1
    with RealAdapter(desk.w, desk, desk.journal, (LAUNCH, TYPE), approved=True, require_direct=True) as a:
        rt = start(a)
        assert len(desk.reads) == 2 and desk.reads[-1][1]
        rt.tick(deterministic=True)
        complete(rt, a)
        rt.tick(deterministic=True)
        assert len(desk.calls) == 1 and rt.status == "READY"
        desk.effect = False
        rt.post(Event("observe", a.change()))
        rt.tick(deterministic=True)
        complete(rt, a)
        rt.tick(deterministic=True)
        assert len(desk.calls) == 2 and rt.status == "UNKNOWN"


@pytest.mark.parametrize("fault", ["missing", "effect", "two_times", "reversed", "same_time", "ambiguous"])
def test_direct_evidence_cannot_skip_a_changed_target_or_conflicting_clocks(desk, monkeypatch, fault):
    desk.seq = 3
    clocks = {"two_times": (2, 0.2), "reversed": (3, 0.2), "same_time": (3, 0.1)}

    def alter(snap):
        seq, t = snap.uia_capture
        if seq == 4:
            if fault in clocks:
                origin, age = clocks[fault]
                return replace(snap, uia_capture=(2, t - 0.1), ocr_capture=(origin, t - age))
            return replace(snap, uia_capture=(3, t - 0.1))
        if seq == 5:
            items = {"missing": (), "effect": (READY,), "ambiguous": (BUTTON, BUTTON)}[fault]
            return replace(snap, items=items, ocr=False, ocr_capture=None)
        return snap

    timed(desk, monkeypatch, change=alter)
    step = LAUNCH if fault in clocks else RUN
    with RealAdapter(desk.w, desk, desk.journal, (step,), approved=True, require_direct=True) as a:
        rt = start(a)
        assert len(desk.reads) == (1 if fault in clocks else 2)
        rt.tick(deterministic=True)
        assert not a.observe().controls and not desk.calls and not rt.ledger


def test_direct_evidence_only_for_published_observation(desk):
    with RealAdapter(desk.w, desk, desk.journal, (TYPE,), approved=True, require_direct=True) as a:
        desk.items = ()
        rt = start(a)
        desk.items = (EDIT,)
        update = a.change()
        rt.tick(deterministic=True)
        assert rt.status == "READY" and not desk.calls and not rt.ledger
        rt.post(Event("observe", update))
        rt.tick(deterministic=True)
        complete(rt, a)
        assert len(desk.calls) == 1 and rt.status == "DONE"


def test_direct_evidence_unavailable_recorder(desk, monkeypatch):
    monkeypatch.setattr("adaptive.observation_memory.ObservationMemory", lambda task: None)
    with RealAdapter(desk.w, desk, desk.journal, (TYPE,), approved=True, require_direct=True) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert not desk.reads and not desk.calls and not rt.ledger


def test_direct_evidence_fixture_entry(monkeypatch):
    import sys
    import smoke_adaptive_real as smoke

    seen = []
    monkeypatch.setattr(smoke, "desktop", lambda: {})
    monkeypatch.setattr(smoke, "ensure_dpi_aware", lambda: None)
    monkeypatch.setattr(smoke.multiprocessing, "set_executable", lambda path: None)
    monkeypatch.setattr(smoke, "live", lambda report, **kw: seen.append(kw) or True)
    monkeypatch.setattr(sys, "argv", ["smoke", "--live-fixture", "--require-direct"])
    assert smoke.main() == 0
    assert seen[0]["require_direct"] is True


@pytest.mark.parametrize("mutation", [
    {"target": "fixture"}, {"outcome": "clicked"}, {"allowed": ("ui.move",)}, {"controls": ()},
    {"text_slots": {"body": "other"}}, {"intent": "private value"}, {"forbidden": ("ui.type.1",)},
])
def test_goal_is_sealed_before_model_or_act(desk, mutation):
    with make(desk) as a:
        rt = Runtime(None, a)
        rt.post(Event("goal", a.goal.model_copy(update=mutation)))
        assert rt.request_plan() is None
        rt.tick(deterministic=True)
        assert rt.status == "CLARIFY" and not desk.calls


@pytest.mark.parametrize("reply", [
    '{"decision":"ACT","option_id":"act","x":4}',
    '{"decision":"ACT","option_id":"act","text":"override"}',
    '{"decision":"CALL","tool":"ui.type","arguments":{}}',
])
def test_models_have_no_argument_channel(desk, reply):
    with make(desk) as a, InferenceBroker(lambda req, timeout: reply) as broker:
        rt = Runtime(broker, a)
        rt.post(Event("goal", a.goal))
        rt.pump()
        rt.post(Event("guide", guide(a), rt.version))
        rt.tick().result(2)
        rt.pump()
        assert "refused:executor" in rt.log and not desk.calls


@pytest.mark.parametrize("fault", [
    "hwnd", "pid", "started", "klass", "foreground", "epoch", "rect", "seq", "stale", "future",
    "patch", "focus", "password", "occupied", "overlap", "duplicate", "hidden", "replacement", "bounds",
    "disabled", "uia", "occluded", "child", "pending",
])
def test_live_preflight_refusal_is_terminal(desk, fault):
    with make(desk) as a:
        rt = start(a)
        if fault in {"hwnd", "pid", "started", "klass"}:
            desk.w = replace(desk.w, **{fault: "other" if fault == "klass" else 987})
        elif fault == "foreground":
            desk.foreground = False
        elif fault == "epoch":
            desk.epoch = "different"
        elif fault == "seq":
            desk.seq = -2
        elif fault == "rect":
            desk.rect = (31, 45, 191, 145)
        elif fault == "stale":
            desk.age = 31
        elif fault == "future":
            desk.age = -1
        elif fault == "patch":
            desk.image.putpixel(EDIT.center, (9, 0, 0))
        elif fault == "focus":
            desk.focused = False
        elif fault == "password":
            desk.writable = False
        elif fault == "occupied":
            desk.value = "already there"
        elif fault == "overlap":
            desk.items += (replace(BUTTON, box=EDIT.box),)
        elif fault == "duplicate":
            desk.items += (replace(EDIT, box=BUTTON.box),)
        elif fault == "hidden":
            desk.items = ()
        elif fault == "replacement":
            desk.items = (replace(EDIT, key=(99,)),)
        elif fault == "bounds":
            desk.items = (replace(EDIT, box=(-1, 5, 85, 28)),)
        elif fault == "disabled":
            desk.items = (replace(EDIT, allowed=False),)
        elif fault == "uia":
            desk.uia = False
        elif fault in {"occluded", "child"}:
            desk.child = 0 if fault == "occluded" else 87
        elif fault == "pending":
            from screen_control.core import Request
            desk.journal.claim(Request(desk.w, "invoke", label="old"), "P0")
        rt.tick(deterministic=True)
        assert rt.status == "BLOCKED" and not rt.ledger and not desk.calls
        rt.tick(deterministic=True)
        assert not desk.calls


@pytest.mark.parametrize("fault", ["bad_ocr", "no_ocr", "no_uia", "ambiguous", "denied", "preexisting"])
def test_visual_fallback_never_overrides_denial_or_missing_evidence(desk, fault):
    if fault == "bad_ocr":
        desk.items = (replace(PAINT, allowed=False),)
    elif fault == "no_ocr":
        desk.ocr = False
    elif fault == "no_uia":
        desk.uia = False
    elif fault == "ambiguous":
        desk.items += (PAINT,)
    elif fault == "denied":
        desk.items += (replace(BUTTON, label="Launch", allowed=False),)
    else:
        desk.items += (replace(READY, label="Finished"),)
    with make(desk, LAUNCH) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert not desk.calls and not rt.ledger


@pytest.mark.parametrize("status,expected", [
    ("verified", "UNKNOWN"), ("sent", "UNKNOWN"), ("unknown", "UNKNOWN"),
    ("blocked", "BLOCKED"), ("exception", "UNKNOWN"),
])
def test_ack_is_not_evidence_and_unresolved_never_replays(desk, status, expected):
    desk.result = status
    desk.effect = False
    with make(desk) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        complete(rt, a)
        assert rt.status == expected and not rt.history
        rt.tick(deterministic=True)
        assert len(desk.calls) == 1
        assert not a.goal_met(a.goal)


def test_stop_while_dispatch_pending_and_wrong_receipt(desk):
    desk.release.clear()
    with make(desk) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert desk.entered.wait(1)
        assert a.complete(rt.inflight_id) is None
        with pytest.raises(ValueError):
            a.complete("other")
        with pytest.raises(RuntimeError):
            a.send(Operation("other", next(iter(a.capabilities))))
        rt.tick(deterministic=True)
        rt.post(Event("stop"))
        rt.pump()
        assert rt.status == "STOPPED"
        desk.release.set()
        receipt = complete(rt, a)
        assert receipt.status == "failed" and not desk.value and len(desk.calls) == 1
        with pytest.raises(ValueError):
            a.complete(receipt.action_id)


def test_timeout_cancels_queued_work(desk):
    now = [1]
    desk.release.clear()
    with make(desk) as a:
        rt = start(a, clock=lambda: now[0])
        rt.tick(deterministic=True)
        assert desk.entered.wait(1)
        now[0] += 11
        rt.pump()
        assert rt.status == "UNKNOWN"
        desk.release.set()
    assert not desk.value and len(desk.calls) == 1


def test_forged_ack_cannot_advance_even_if_text_matches(desk):
    desk.release.clear()
    with make(desk) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert desk.entered.wait(1)
        desk.value = TYPE.text
        rt.post(Event("receipt", ActionReceipt(action_id=rt.inflight_id, status="ack")))
        rt.pump()
        desk.release.set()
        assert rt.status == "UNKNOWN" and not rt.history


def test_value_set_and_later_drift(desk):
    text = "a" * 256
    with make(desk, replace(TYPE, kind="set", text=text)) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        complete(rt, a)
        assert rt.status == "DONE" and desk.value == text
        desk.value = text + "!"
        assert not a.goal_met(a.goal)


def test_foreground_mutex_refusal_is_known_before_dispatch(desk, monkeypatch):
    def occupied(*args):
        raise Refused("foreground busy")

    monkeypatch.setattr(worker, "dispatch", occupied)
    with make(desk) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert complete(rt, a).status == "failed"
        assert rt.status == "BLOCKED" and not rt.history and not desk.calls


def test_published_control_patch_covers_the_control_edges(desk):
    with make(desk) as a:
        rt = start(a)
        desk.image.putpixel((7, 7), (17, 8, 3))  # inside the Edit but outside the center sample
        rt.tick(deterministic=True)
        assert not rt.ledger and not desk.calls


def test_ocr_receipt_needs_an_independent_new_result(desk):
    with make(desk, LAUNCH) as a:
        desk.effect = False
        rt = start(a)
        rt.tick(deterministic=True)
        assert desk.entered.wait(1)
        desk.items += (replace(READY, label="Finished", key=(), source="ocr"),)
        complete(rt, a)
        assert rt.status == "DONE" and desk.journal.pending(desk.w) is None
        desk.items += (desk.items[-1],)
        assert not a.goal_met(a.goal)


@pytest.mark.parametrize("fault", ["uia", "child", "focus", "class", "style", "readonly", "ok"])
def test_native_reader_fails_closed_before_wm_gettext(desk, monkeypatch, fault):
    from types import SimpleNamespace
    from unittest.mock import Mock
    from adaptive.real_adapter import _inspect_edit

    channel = Mock()
    reader = Mock(return_value=TYPE.text)
    el = SimpleNamespace(CurrentNativeWindowHandle=0 if fault == "child" else desk.child,
                         GetRuntimeId=lambda: () if fault == "uia" else EDIT.key)
    monkeypatch.setattr(windows, "ensure_dpi_aware", lambda: None)
    monkeypatch.setattr(windows, "automation", lambda w: (None, None, None))
    monkeypatch.setattr(windows, "named", lambda *a, **kw: el)
    monkeypatch.setattr(windows, "pattern", lambda *a: SimpleNamespace(CurrentIsReadOnly=fault == "readonly"))
    monkeypatch.setattr(windows, "receiver", lambda w: 0 if fault == "focus" else desk.child)
    monkeypatch.setattr(windows, "gui", SimpleNamespace(
        GetClassName=lambda child: "Button" if fault == "class" else "Edit",
        GetWindowLong=lambda *a: 0x800 if fault == "style" else 0,
    ))
    monkeypatch.setattr(windows, "native_text", reader)
    _inspect_edit(channel, desk.w, EDIT, desk.child, TYPE.text)
    channel.send.assert_called_once_with(fault == "ok")
    assert reader.call_count == int(fault == "ok")


def test_uia_has_priority_and_does_not_depend_on_ocr(desk):
    desk.ocr = False
    with make(desk, RUN) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert rt.inflight_id
        complete(rt, a)
        assert rt.status == "DONE" and desk.calls[0].kind == "invoke"
        assert not any(need_ocr for _, need_ocr in desk.reads)


@pytest.mark.parametrize("source", ["uia", "ocr"])
@pytest.mark.parametrize("fault", ["old", "missing", "future", "current"])
def test_outcome_must_be_read_by_its_own_source_after_receipt(desk, monkeypatch, source, fault):
    def alter(snap):
        if READY not in snap.items:
            return snap
        n, t = snap.frame.seq, snap.frame.taken
        chosen = replace(READY, source=source, key=READY.key if source == "uia" else ())
        stamp = {"old": (1, 0.01), "missing": None, "future": (n + 1, t + 1), "current": (n, t)}[fault]
        return replace(snap, items=(chosen,), **{source + "_capture": stamp})

    timed(desk, monkeypatch, change=alter)
    with make(desk, RUN) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert complete(rt, a).status == "ack"
        assert rt.status == ("DONE" if fault == "current" else "UNKNOWN")
        assert (desk.journal.pending(desk.w) is None) == (fault == "current")
        rt.tick(deterministic=True)
        assert len(desk.calls) == 1


def test_no_visual_matching_over_unknown_native_child(desk):
    desk.child = 99
    with make(desk, LAUNCH) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        assert rt.status == "BLOCKED" and not desk.calls


def test_approved_order_and_snapshot_required_between_steps(desk):
    with make(desk, TYPE, RUN) as a:
        rt = Runtime(None, a)
        rt.post(Event("goal", a.goal))
        rt.pump()
        plan = guide(a)
        rt.post(Event("guide", plan.model_copy(update={"steps": plan.steps[::-1]}), rt.version))
        rt.tick(deterministic=True)
        assert not desk.calls and not rt.ledger
        rt.post(Event("guide", plan, rt.version))
        rt.tick(deterministic=True)
        complete(rt, a)
        rt.tick(deterministic=True)  # no new observation since the first action
        assert len(desk.calls) == 1 and rt.status == "BLOCKED"


def test_end_state_needs_second_read_and_failure_is_terminal(desk, monkeypatch):
    def read_once(*args):
        matched = desk.edit_matches(*args)
        if args[-1]:
            desk.value = "drift"
        return matched

    monkeypatch.setattr("adaptive.real_adapter._edit_matches", read_once)
    with make(desk) as a:
        rt = start(a)
        rt.tick(deterministic=True)
        complete(rt, a)
        assert rt.status == "UNKNOWN" and len(rt.history) == 1
        desk.value = TYPE.text
        rt.tick(deterministic=True)
        assert rt.status == "UNKNOWN" and len(desk.calls) == 1


def test_worker_local_verification_does_not_release_the_journal(desk):
    from screen_control.core import Grounding, Request, execute

    req = Request(desk.w, "type", text="demo", runtime=EDIT.key, grounding=Grounding(EDIT.box, desk.child))
    result = execute(req, desk.journal, lambda: ("P2", lambda: None, lambda: None, lambda: True), lambda: False)
    assert result.status == "sent" and desk.journal.pending(desk.w)[0] == req.action_id


@pytest.mark.parametrize("fault", ["patch", "overlap", "password", "focus", "occupied", "child", "none"])
def test_p0_rechecks_after_journal_claim(desk, monkeypatch, fault):
    from types import SimpleNamespace
    from screen_control import scene
    from screen_control.core import Grounding, Request, execute

    original = desk.read(None).frame
    bound = Grounding(EDIT.box, desk.child)
    req = Request(desk.w, "set", label=EDIT.label, runtime=EDIT.key, text=TYPE.text, grounding=bound)
    writes = []
    value = SimpleNamespace(CurrentIsReadOnly=False, CurrentValue=TYPE.text, SetValue=writes.append)
    el = SimpleNamespace(CurrentNativeWindowHandle=desk.child, GetRuntimeId=lambda: EDIT.key)
    api = SimpleNamespace(CompareElements=lambda a, b: a == b)
    monkeypatch.setattr(windows, "automation", lambda w: (None, api, None))
    monkeypatch.setattr(windows, "named", lambda *a: el)
    monkeypatch.setattr(windows, "pattern", lambda *a: value)
    monkeypatch.setattr(windows, "ensure_dpi_aware", lambda: None)
    monkeypatch.setattr(windows, "rect", lambda w, desktop: desk.rect)
    monkeypatch.setattr(windows, "receiver", lambda w: desk.child if desk.focused else 0)
    monkeypatch.setattr(windows, "gui", SimpleNamespace(GetClassName=lambda child: "Edit", GetWindowLong=lambda *a: 0))
    monkeypatch.setattr(windows, "native_text", lambda child: desk.value)
    monkeypatch.setattr(windows, "capture", lambda *a: desk.read(None).frame)
    monkeypatch.setattr(scene, "scan", lambda *a: desk.items)
    claim = desk.journal.claim

    def race(request, route):
        claim(request, route)
        if fault == "patch":
            desk.image.putpixel(EDIT.center, (1, 1, 1))
        elif fault == "overlap":
            desk.items += (EDIT,)
        elif fault == "password":
            desk.items = (replace(EDIT, allowed=False),)
        elif fault == "focus":
            desk.focused = False
        elif fault == "occupied":
            desk.value = "existing"
        elif fault == "child":
            desk.child += 1

    monkeypatch.setattr(desk.journal, "claim", race)

    def prepare():
        return windows.prepare(req, original, desk.epoch, bound.child, 0, lambda: False)

    result = execute(req, desk.journal, prepare, lambda: False)
    if fault == "none":
        assert result.status == "sent" and writes == [TYPE.text]
    else:
        assert result.status == "blocked" and not writes


@pytest.mark.parametrize("fault", ["locked", "inactive", "busy", "no_foreground"])
def test_live_fixture_refuses_before_spawning(desk, monkeypatch, fault):
    import smoke_adaptive_real as smoke
    import smoke_desktop_loop

    def forbidden(*args):
        pytest.fail("must not start a fixture on a busy or locked desktop")

    monkeypatch.setattr(smoke_desktop_loop, "target", forbidden)
    monkeypatch.setattr(smoke, "sleep", lambda delay: None)
    info = dict(active=fault != "inactive", unlocked=fault != "locked", foreground=fault != "no_foreground",
                idle_ms=0 if fault == "busy" else 6000)
    monkeypatch.setattr(smoke, "desktop", lambda: info)
    report = {"desktop": info}
    assert not smoke.live(report) and report["blocked"] == "desktop"
