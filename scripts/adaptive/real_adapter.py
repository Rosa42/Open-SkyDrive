"""Confirmed single-window adapter for the experimental adaptive runtime.

The caller owns the started View and the approval UI. No window discovery,
model startup, focus acquisition or ambient capture takes place on import.
"""

from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from hashlib import blake2b
from threading import Event
from time import monotonic
from types import MappingProxyType
from uuid import uuid4

from local_guides import RISK, SENSITIVE
from screen_control import windows, worker
from screen_control.core import Grounding, Journal, Refused, Request, Window, check_patch
from screen_control.evidence import check_refresh, record_control
from screen_control.loop import Step, candidates, fresh_outcome, matches, norm, outcome_items
from screen_control.scene import Element, Snapshot, View

from .contracts import ActionReceipt, GoalSpec
from .fixture import Control, FixtureAdapter, Observation, Operation, contains


def _inspect_edit(channel, w, item, child, expected):
    """Do not let a hung WM_GETTEXT or UIA provider stall the owner indefinitely."""
    try:
        windows.ensure_dpi_aware()
        windows.check(w)
        ctx = windows.automation(w)
        el = windows.named(w, item.label, ctx, edit=True)
        if (el is None or tuple(el.GetRuntimeId()) != item.key or el.CurrentNativeWindowHandle != child
                or windows.receiver(w) != child or windows.gui.GetClassName(child).lower() != "edit"
                or windows.gui.GetWindowLong(child, -16) & 0x800):
            raise Refused("输入框不可用")
        value = windows.pattern(el, ctx[0], "Value")
        if value and value.CurrentIsReadOnly:
            raise Refused("输入框只读")
        matched = windows.native_text(child) == expected
        windows.check(w)
        channel.send(matched and windows.receiver(w) == child)
    except Exception:
        channel.send(False)
    finally:
        channel.close()


def _edit_matches(w, item, child, expected):
    return worker.Worker(_inspect_edit, w, item, child, expected).call(timeout=3) is True


def _validate(step):
    if not isinstance(step, Step) or step.kind not in {"type", "set", "invoke"}:
        raise Refused("未注册的桌面操作")
    for value in (step.label, step.text, step.expect):
        if not isinstance(value, str) or not value.isprintable() or SENSITIVE.search(norm(value)) or RISK.search(norm(value)):
            raise Refused("敏感或高风险操作")
    if not step.label.strip() or len(step.label) > 80 or len(step.expect) > 80:
        raise Refused("需要明确的控件")
    if step.kind == "invoke":
        if step.text or not step.expect.strip():
            raise Refused("点击需要独立的终态")
    elif not 1 <= len(step.text) <= 256 or step.expect:
        raise Refused("需要单个授权文本槽")


@dataclass(frozen=True)
class _Binding:
    scene: Snapshot
    item: Element
    child: int


class RealAdapter(FixtureAdapter):
    """One confirmed sequence. Only the Runtime owner consumes receipts."""

    block_on_refusal = True

    def __init__(self, window: Window, view: View, journal: Journal, steps, *, approved=False, record_facts=False,
                 require_direct=False):
        if approved is not True:
            raise Refused("需要原入口确认")
        self._steps = tuple(steps)
        if not 1 <= len(self._steps) <= 12 or window != view.w or not view.epoch:
            raise Refused("需要单个已绑定窗口和确认步骤")
        for step in self._steps:
            _validate(step)
        self._window_id = window
        self._view = view
        self._epoch = view.epoch
        self._journal = journal
        self._names = tuple(f"ui.{s.kind}.{i}" for i, s in enumerate(self._steps, 1))
        self.capabilities = MappingProxyType(dict.fromkeys(self._names, "readback"))
        self.deterministic = frozenset(self._names)
        self.target = "desktop-" + uuid4().hex
        outcome = "invoked" if self._steps[-1].kind == "invoke" else "typed"
        self.outcomes = frozenset({outcome})
        self._goal = GoalSpec(
            target=self.target, allowed=self._names, outcome=outcome,
            intent="Complete the approved capabilities exactly once in listed order. ACT on the current checkpoint.",
            controls=tuple(f"control-{i}" for i in range(1, len(self._steps) + 1)),
            text_slots={f"slot-{i}": s.text for i, s in enumerate(self._steps, 1) if s.text},
        )
        self._index = 0
        self._stop = Event()
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="adaptive-desktop")
        self._pending = self._ack = self._permit = self._binding = self._last = None
        self.snapshot = None
        self.sent: list[Operation] = []
        self.routes = []
        self._facts = None
        self._require_direct = require_direct is True
        if record_facts is True or self._require_direct:
            from .observation_memory import ObservationMemory

            self._facts = ObservationMemory(self.target)

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def cancel(self):
        self._stop.set()
        if self._facts:
            self._facts.discard(close=True)

    @property
    def fact_stats(self):
        return self._facts.stats if self._facts else {}

    def close(self):
        self.cancel()
        self._pool.shutdown(wait=True, cancel_futures=True)

    @property
    def goal(self):
        return self._goal.model_copy(deep=True)

    def accepts_goal(self, goal):
        return goal == self._goal

    def accepts_plan(self, names):
        return names == self._names[:len(names)]

    def final_readback(self, goal):
        if self._index == len(self._steps):
            return self.goal_met(goal)
        return None

    def model_observation(self, snapshot):
        return {"seq": snapshot.seq, "foreground": snapshot.foreground,
                "controls": [c.id for c in snapshot.controls if c.enabled]}

    def _read(self, step, *, after, stop=None, visual=False, outcome=False, fallback=True):
        w = self._window_id
        windows.check(w)
        token = stop or self._stop
        snap = self._view.read(token, after=after, need_ocr=visual, timeout=10 if visual else 5)
        if step.kind == "invoke" and snap.uia and not visual and fallback:
            if self._require_direct and not outcome and outcome_items(snap, step.expect):
                raise Refused("预期结果已存在")
            label = step.expect if outcome else step.label
            hits = outcome_items(snap, label)
            stale = outcome and any(e.source == "ocr" for e in hits) and (
                snap.ocr_capture is None or snap.ocr_capture[1] <= after
            )
            if (not snap.ocr and not hits) or stale:
                snap = self._view.read(token, after=after, need_ocr=True, timeout=10)
        frame = snap.frame
        frame.fresh(w, self._epoch, 30)
        if (frame.desktop or frame.taken <= after or frame.seq < 1 or not snap.uia
                or (visual and not snap.ocr)):
            raise Refused("缺少同一窗口的新鲜证据")
        windows.check(w)
        return snap

    def _resolve(self, step, snap):
        # candidates checks uniqueness including denied matches. The approved
        # label, never the model, selects the element from that set.
        item = next(e for e in candidates(step, snap) if matches(step, e))
        if item.source == "uia":
            if not item.key:
                raise Refused("缺少控件身份")
        elif item.source != "ocr" or not snap.ocr or step.kind != "invoke":
            raise Refused("不支持的感知来源")
        if step.expect and outcome_items(snap, step.expect):
            raise Refused("预期结果已存在")
        if [e for e in snap.items if contains(e.box, item.center)] != [item]:
            raise Refused("命中不唯一")
        l, t, r, b = item.box
        frame = snap.frame
        frame.screen((l, t))
        frame.screen((r - 1, b - 1))
        child = windows.hit(self._window_id, frame.screen(item.center))
        if not child or (item.source == "ocr" and child != self._window_id.hwnd):
            raise Refused("无命中")
        return _Binding(snap, item, child)

    def observe(self):
        # A published observation is stable until an explicit change event.
        return self.snapshot if self.snapshot is not None else self.change()

    def change(self):
        previous = self._binding if self._facts else None
        prior = self.snapshot
        self._permit = self._binding = None
        w = self._window_id
        index = min(self._index, len(self._steps) - 1)
        step = self._steps[index]
        seq = self.snapshot.seq + 1 if self.snapshot else 1
        rejection = "unbound"
        try:
            if self._require_direct and (self._facts is None or not self._current(self._goal, self._names[index])
                                         or self._journal.pending(w)):
                raise Refused("当前步骤不可用")
            snap = self._read(step, after=monotonic())
            frame = snap.frame
            if frame.seq < seq:
                raise Refused("过期画面")
            bound = self._resolve(step, snap)
            snapshot = self._observation(index, bound)
            if self._facts:
                state = self._observe_binding(bound, snapshot, previous, prior)
                if self._require_direct:
                    if state == "refresh" and not self._stop.is_set():
                        after = monotonic()
                        fresh = self._read(step, after=after, visual=bound.item.source == "ocr", fallback=False)
                        now = self._resolve(step, fresh)
                        if now.item != bound.item or now.child != bound.child:
                            raise Refused("重读时目标已变化")
                        check_refresh(snap, fresh, now.item, after)
                        bound = now
                        snapshot = self._observation(index, bound)
                        state = self._observe_binding(bound, snapshot, None, None)
                    if state != "direct":
                        rejection = None  # This sample already contributed its reason to the counter.
                        raise Refused("未取得当前控件的独立采集证据")
                    if self._stop.is_set() or self._journal.pending(w):
                        raise Refused("未取得当前控件的独立采集证据")
            self.snapshot = snapshot
            self._binding = bound
        except Exception:
            self.snapshot = Observation(self._epoch, seq, w.hwnd, w.pid, w.started, (0, 0, 0, 0), False, ())
            if self._facts:
                self._facts.discard(reason=rejection)
        return self.snapshot

    def _observation(self, index, bound):
        w, frame = self._window_id, bound.scene.frame
        patch = blake2b(frame.image.crop(bound.item.box).tobytes(), digest_size=16).hexdigest()
        control = Control(self._goal.controls[index], bound.item.box, patch)
        return Observation(self._epoch, frame.seq, w.hwnd, w.pid, w.started, frame.rect,
                           True, (control,), frame.taken)

    def _observe_binding(self, current, snapshot, previous, prior):
        # Outside View's lock. Compare private data here, never pass it to the recorder.
        try:
            if self._pending or self._ack or self._index >= len(self._steps):
                self._facts.discard(reason="unbound")
                return
            scene = current.scene
            frame = scene.frame
            continuous = (
                previous is not None and previous.item == current.item and previous.child == current.child
                and previous.scene.frame.rect == frame.rect and previous.scene.frame.seq + 1 == frame.seq
                and previous.scene.frame.taken < frame.taken
                and prior.controls == snapshot.controls
            )
            return record_control(self._facts, self._index, scene, current.item, continuous=continuous)
        except Exception:
            # Shadow mode ignores the result. Strict mode needs positive evidence.
            self._facts.discard(reason="error")

    def _current(self, goal, name):
        return (not self._stop.is_set() and self._pending is None and self._ack is None
                and self.accepts_goal(goal) and self._index < len(self._steps)
                and name == self._names[self._index] and name in goal.allowed and name not in goal.forbidden)

    def ready(self, goal, checkpoint, *, snapshot):
        return (self._current(goal, checkpoint.step.capability_id)
                and (not self._require_direct or (self._binding is not None and self._facts is not None
                                                  and snapshot == self.snapshot)))

    def permits(self, snapshot, goal, operation, *, require_focus=True):
        self._permit = None
        if (not self._current(goal, operation.operation) or snapshot != self.snapshot or self._binding is None
                or operation != Operation(operation.action_id, operation.operation)):
            return False
        try:
            original = self._binding
            frame = original.scene.frame
            frame.fresh(self._window_id, self._epoch, 30)
            step = self._steps[self._index]
            live = self._read(step, after=monotonic(), visual=original.item.source == "ocr")
            now = self._resolve(step, live)
            if (live.frame.seq <= frame.seq or now.item != original.item or now.child != original.child
                    or self._journal.pending(self._window_id)):
                return False
            check_patch(frame, live.frame, now.item.center, bounds=now.item.box)
            if step.text and not _edit_matches(self._window_id, now.item, now.child, ""):
                return False
            windows.check(self._window_id)
            frame.fresh(self._window_id, self._epoch, 30)
            text = goal.text_slots[f"slot-{self._index + 1}"] if step.text else ""
            visual = now.item.source == "ocr"
            req = Request(self._window_id, "click" if visual else step.kind,
                          point=now.item.center if visual else None, label=now.item.label, text=text,
                          action_id=operation.action_id, runtime=now.item.key,
                          grounding=Grounding(now.item.box, now.child))
            self._permit = operation, req, original
            return not self._stop.is_set()
        except Exception:
            return False

    def send(self, operation):
        if (not self._current(self._goal, operation.operation) or not self._permit
                or self._permit[0] != operation or any(op.action_id == operation.action_id for op in self.sent)):
            raise RuntimeError("no current single-use permission")
        _, req, bound = self._permit
        self._permit = None
        if self._facts:
            self._facts.discard()
        self.sent.append(operation)
        future = self._pool.submit(worker.dispatch, self._journal.path, req, bound.scene.frame,
                                   self._epoch, bound.child, self._stop)
        self._pending = operation, bound, future

    def complete(self, action_id):
        """Nonblocking poll. No caller-supplied status or simulated effect."""
        if not self._pending or self._pending[0].action_id != action_id:
            raise ValueError("no such pending action")
        operation, bound, future = self._pending
        if not future.done():
            return None
        self._pending = None
        status = "unknown"
        try:
            result = future.result()
            self.routes.append((result.route, bound.item.source))
            if result.status in {"verified", "sent"}:
                self._ack = operation, bound, result.status, monotonic()
                status = "ack"
            elif result.status == "blocked":
                status = "failed"
        except Refused:
            # foreground() can refuse the lock before a worker is started.
            status = "failed"
        except Exception:
            pass
        if status != "ack":
            self.cancel()
        return ActionReceipt(action_id=action_id, status=status)

    def _readback(self, step, bound, after):
        # A stop closes the write channel. The already-issued action may
        # still be reconciled, using a new read-only sample.
        snap = self._read(step, after=after, stop=Event(), outcome=True)
        if snap.frame.rect != bound.scene.frame.rect or snap.frame.seq <= bound.scene.frame.seq:
            return False
        if step.kind == "invoke":
            return fresh_outcome(bound.scene, snap, step.expect, after)
        now = self._resolve(step, snap)
        return (now.item == bound.item and now.child == bound.child
                and _edit_matches(self._window_id, now.item, now.child, step.text))

    def verify(self, verifier_id, operation):
        if not self._ack or self._ack[0] != operation or verifier_id != "readback":
            return False
        _, bound, status, after = self._ack
        self._ack = None
        step = self._steps[self._index]
        verified = False
        try:
            if not self._readback(step, bound, after):
                return False
            if status == "sent" and not self._journal.confirm(self._window_id, operation.action_id):
                return False
            self._last = bound
            self._index += 1
            self._binding = None
            verified = True
            return True
        finally:
            if not verified:
                self.cancel()

    def goal_met(self, goal):
        if not self.accepts_goal(goal) or self._index != len(self._steps):
            return False
        try:
            return self._readback(self._steps[-1], self._last, monotonic())
        except Exception:
            return False
