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

    def check(self, w):
        if w != self.w or not self.foreground:
            raise Refused("window changed")

    def read(self, stop, *, after=0, need_ocr=False, timeout=5):
        self.seq += 1
        self.reads.append((after, need_ocr))
        frame = Frame(self.w, self.rect, self.epoch, self.seq, monotonic() - self.age, self.image.copy())
        return Snapshot(frame, self.items, self.uia, self.ocr)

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
    monkeypatch.setattr(windows, "hit", lambda w, pos: d.child)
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


def test_real_contract_both_roles_and_three_independent_readbacks(desk):
    requests = []

    def answer(req, timeout):
        requests.append(req)
        if req.role == "planner":
            return guide(a).model_dump_json()
        return '{"decision":"ACT","option_id":"act"}'

    with make(desk, TYPE, RUN, LAUNCH) as a, InferenceBroker(answer) as broker:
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


def test_no_approval_no_observation(desk):
    with pytest.raises(Refused):
        RealAdapter(desk.w, desk, desk.journal, (TYPE,))
    assert not desk.reads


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
