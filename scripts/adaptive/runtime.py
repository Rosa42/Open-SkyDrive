"""Owner-thread state machine for the controlled experiment."""

from collections import deque
from dataclasses import asdict, dataclass
import json
import math
from threading import Event as StopToken, Lock, get_ident
from time import monotonic
from uuid import uuid4

from . import strict_json
from .contracts import ActionReceipt, Checkpoint, Event, GoalSpec, Guidance, Option, Plan, TOOLS, Version
from .executor import executor_request, parse_decision
from .fixture import FixtureAdapter, Observation, Operation
from .planner import plan_request

_PASSIVE = tuple(Option(kind, kind.lower()) for kind in ("WAIT", "OBSERVE", "DEFER", "ASK_USER", "STOP_PROPOSAL"))


@dataclass
class _Intent:
    checkpoint: Checkpoint
    goal_revision: int
    snapshot: Observation
    operations: tuple[Operation, ...]
    index: int = 0
    deadline: float | None = None


class Runtime:
    """Call pump/tick/request_plan on the creating thread. Any thread may post events."""

    def __init__(self, broker, adapter: FixtureAdapter, *, action_timeout=10, clock=monotonic):
        if not isinstance(adapter, FixtureAdapter):
            raise TypeError("adaptive experiment requires the FixtureAdapter")
        if not math.isfinite(action_timeout) or action_timeout <= 0:
            raise ValueError("invalid action timeout")
        self._broker = broker
        self._adapter = adapter
        self._clock = clock
        self._timeout = action_timeout
        self._owner = get_ident()
        self._gate = Lock()
        self._stop = StopToken()
        self._events = deque()
        self._jobs = []
        self._run_id = uuid4().hex
        self._next_checkpoint = 0
        self._goal = None
        self._plan = Plan()
        self._version = Version(0, 0, 0)
        self._snapshot = adapter.observe()
        self._suggestion = None
        self._intent = None
        self._history: list[Checkpoint] = []
        self._verified = set()
        self._ledger = {}
        self._transitions = []
        self._log = []
        self._fault = None
        self._confirmed = False
        self._hold = False
        self.last_decision = None

    @property
    def version(self):
        return self._version

    @property
    def plan(self):
        return self._plan

    @property
    def suggestion(self):
        return self._suggestion

    @property
    def history(self):
        return tuple(self._history)

    @property
    def ledger(self):
        return dict(self._ledger)

    @property
    def transitions(self):
        return tuple(self._transitions)

    @property
    def log(self):
        return tuple(self._log)

    @property
    def inflight_id(self):
        if self._intent is not None and self._intent.deadline is not None:
            return self._intent.operations[self._intent.index].action_id
        return None

    @property
    def status(self):
        if self._stop.is_set():
            return "STOPPED"
        if self._fault:
            return self._fault
        if self._intent is not None:
            return "IN_FLIGHT"
        if self._goal is None or self._hold:
            return "CLARIFY"
        if self._plan.checkpoints and self._current() is None and (
                self._confirmed or self._adapter.goal_met(self._goal)):
            return "DONE"
        return "READY"

    def post(self, event: Event):
        if event.kind == "stop":
            # A live preflight may still hold the state-machine lock.
            self._adapter.cancel()
        # Copy mutable user slots before crossing the thread boundary.
        if event.kind == "goal" and isinstance(event.payload, GoalSpec):
            event = Event(event.kind, event.payload.model_copy(deep=True), event.version)
        with self._gate:
            if event.kind == "stop":
                self._stop.set()
            self._events.append((self._clock(), event))

    def pump(self):
        self._assert_owner()
        with self._gate:
            self._pump()

    def request_plan(self, *, timeout=30):
        self._assert_owner()
        with self._gate:
            self._pump()
            if self._goal is None or self.status in {"STOPPED", "UNKNOWN", "BLOCKED", "DONE"}:
                return None
            active = self._job("planner")
            if active is not None:
                return active
            anchors = [item.id for item in self._pending_checkpoints() if not self._claimed(item)] + ["$end"]
            context = {**self._context(), "pending": [self._checkpoint_data(item)
                                                     for item in self._pending_checkpoints()]}
            request = plan_request(context, self._catalog(), anchors)
            return self._submit(request, timeout)

    def tick(self, *, deterministic=False, timeout=30):
        self._assert_owner()
        with self._gate:
            had_intent = self._intent is not None
            self._pump()
            if self.status not in {"READY", "IN_FLIGHT"} or (had_intent and self._intent is None):
                return None
            options = self._options()
            if deterministic:
                if Option("ACT", "act") in options:
                    self._begin()
                return None
            active = self._job("executor")
            if active is not None:
                return active
            context = {**self._context(), "options": [asdict(option) for option in options]}
            request = executor_request(context, options, self._snapshot, self._goal)
            return self._submit(request, timeout)

    def _assert_owner(self):
        if get_ident() != self._owner:
            raise RuntimeError("only the Runtime owner can advance state")

    def _submit(self, request, timeout):
        job = self._broker.submit(request, timeout)
        self._jobs.append((request.role, self.version, job))
        return job

    def _job(self, role):
        return next((job for name, version, job in self._jobs if name == role and version == self.version), None)

    def _bump(self, *, goal=False, plan=False):
        version = self.version
        self._version = Version(version.goal_revision + goal, version.plan_revision + plan, version.event_sequence + 1)
        self._suggestion = None
        for _, _, job in self._jobs:
            job.cancel()

    def _pump(self):
        while self._events:
            received, event = self._events.popleft()
            self._expire(received)
            self._handle(event)
        self._expire(self._clock())
        if self._intent is not None and self._intent.deadline is None:
            self._send_next()
        pending = self._jobs
        self._jobs = []
        for role, version, job in pending:
            if not job.done():
                if version != self.version:
                    job.cancel()
                self._jobs.append((role, version, job))
                continue
            reply = job.result()
            if self._stop.is_set() or version != self.version:
                self._log.append(f"stale:{role}")
            elif reply.status != "ok":
                self._log.append(f"{reply.status}:{role}")
            else:
                self._handle_reply(role, reply.content)

    def _handle(self, event):
        if event.kind == "stop":
            self._bump()
        elif event.kind == "receipt" and isinstance(event.payload, ActionReceipt):
            try:
                self._receipt(ActionReceipt.model_validate(event.payload))
            except ValueError:
                self._log.append("refused:receipt")
        elif event.kind == "observe":
            self._observe(event.payload)
        elif not self._stop.is_set():
            if event.kind == "goal":
                self._set_goal(event.payload)
            elif event.kind in {"guide", "accept"}:
                guidance = event.payload if event.kind == "guide" else self._suggestion
                try:
                    guidance = Guidance.model_validate(guidance)
                    if event.version != self.version or not self._can_edit(guidance):
                        raise ValueError("stale or unsafe guidance")
                except ValueError:
                    self._log.append("refused:guidance")
                else:
                    self._edit(guidance)

    def _set_goal(self, goal):
        # A malformed new goal invalidates the old unclaimed plan as well.
        if self._intent is not None:
            self._adapter.cancel()
        if isinstance(goal, GoalSpec):
            try:
                goal = GoalSpec.model_validate(goal)
            except ValueError:
                goal = None
        if (not isinstance(goal, GoalSpec) or goal.target != self._adapter.target
                or goal.outcome not in self._adapter.outcomes
                or not set(goal.allowed) <= self._adapter.capabilities.keys()
                or not set(goal.allowed) - set(goal.forbidden)
                or not goal.intent.strip() or not self._adapter.accepts_goal(goal)):
            goal = None
            self._log.append("clarify:goal")
        self._goal = goal
        self._confirmed = False
        self._hold = False
        self._plan = Plan()
        self._bump(goal=True, plan=True)

    def _observe(self, snapshot):
        if not isinstance(snapshot, Observation) or snapshot != self._adapter.observe():
            return
        if snapshot.epoch == self._snapshot.epoch and snapshot.seq <= self._snapshot.seq:
            return
        self._snapshot = snapshot
        self._bump()

    def _catalog(self):
        return {
            cap: self._adapter.capabilities[cap]
            for cap in self._goal.allowed if cap not in self._goal.forbidden
        }

    def _claimed(self, checkpoint):
        return checkpoint.action_id in self._verified or (
            self._intent is not None and self._intent.checkpoint == checkpoint
        )

    def _pending_checkpoints(self):
        return tuple(item for item in self.plan.checkpoints if item.action_id not in self._verified)

    def _current(self):
        return next(iter(self._pending_checkpoints()), None)

    def _can_edit(self, guidance, *, suggest=False):
        if self._goal is None or self._fault or (not suggest and self._intent is not None):
            return False
        pending = [item.id for item in self._pending_checkpoints() if not self._claimed(item)]
        if guidance.anchor != "$end" and guidance.anchor not in pending:
            return False
        if not guidance.steps and (guidance.kind == "INSERT_BEFORE" or guidance.anchor == "$end"):
            return False
        catalog = self._catalog()
        if any(catalog.get(step.capability_id) != step.verifier_id for step in guidance.steps):
            return False
        before = self._anchor(guidance)
        retained = len(self.plan.checkpoints) if guidance.kind == "INSERT_BEFORE" else before
        if retained + len(guidance.steps) > 32:
            return False
        names = tuple(cp.step.capability_id for cp in self.plan.checkpoints)
        suffix = names[before:] if guidance.kind == "INSERT_BEFORE" else ()
        return self._adapter.accepts_plan(names[:before] + tuple(s.capability_id for s in guidance.steps) + suffix)

    def _anchor(self, guidance):
        return next((index for index, item in enumerate(self.plan.checkpoints) if item.id == guidance.anchor),
                    len(self.plan.checkpoints))

    def _edit(self, guidance):
        before = self._anchor(guidance)
        inserted = []
        for step in guidance.steps:
            self._next_checkpoint += 1
            checkpoint_id = f"cp-{self._next_checkpoint}"
            inserted.append(Checkpoint(checkpoint_id, f"{self._run_id}/{checkpoint_id}", step))
        suffix = self.plan.checkpoints[before:] if guidance.kind == "INSERT_BEFORE" else ()
        self._plan = Plan(self.plan.checkpoints[:before] + tuple(inserted) + suffix)
        self._hold = False
        self._bump(plan=True)

    @staticmethod
    def _checkpoint_data(item):
        return {"id": item.id, "action_id": item.action_id, **item.step.model_dump(mode="json")}

    def _context(self):
        current = self._current()
        return {
            **asdict(self.version),
            "goal": self._goal.model_dump(mode="json", exclude={"text_slots"}),
            "text_slots": list(self._goal.text_slots),
            "checkpoint": self._checkpoint_data(current) if current else None,
            "history": [self._checkpoint_data(item) for item in self.history[-8:]],
            "verified_count": len(self.history),
            "inflight_action": self.inflight_id,
            "observation": self._adapter.model_observation(self._snapshot),
        }

    def _options(self):
        checkpoint = self._current()
        if checkpoint is None or self._intent is not None:
            return _PASSIVE
        capability = checkpoint.step.capability_id
        if capability in self._adapter.deterministic:
            if not self._adapter.ready(self._goal, checkpoint, snapshot=self._snapshot):
                return _PASSIVE
            return (Option("ACT", "act"), *_PASSIVE)
        if not self._goal.controls or ("text_slot" in TOOLS[capability].parameters.model_fields and not self._goal.text_slots):
            return _PASSIVE
        return (Option("CALL", capability), *_PASSIVE)

    def _handle_reply(self, role, content):
        try:
            if role == "planner":
                data = strict_json.loads(content)
                guidance = Guidance.model_validate_json(json.dumps(data))
                if not self._can_edit(guidance, suggest=True):
                    raise ValueError("illegal edit")
                self._suggestion = guidance
                return
            if self.status not in {"READY", "IN_FLIGHT"}:
                return
            selection, args = parse_decision(content, self._options())
            self.last_decision = selection.decision
            if selection.decision in {"ACT", "CALL"}:
                self._begin(args)
            elif selection.decision in {"ASK_USER", "STOP_PROPOSAL"}:
                self._hold = True
                self._bump()
            elif selection.decision == "OBSERVE":
                self._observe(self._adapter.change())
        except (ValueError, TypeError):
            self._log.append(f"refused:{role}")

    def _begin(self, args=None):
        checkpoint = self._current()
        capability = checkpoint.step.capability_id
        if args is None:
            operations = (Operation(checkpoint.action_id, capability),)
        else:
            if (args.epoch, args.seq) != (self._snapshot.epoch, self._snapshot.seq):
                raise ValueError("stale tool snapshot")
            text_slot = getattr(args, "text_slot", None)
            if text_slot is not None and text_slot not in self._goal.text_slots:
                raise ValueError("unauthorized text slot")
            point = (args.x, args.y) if hasattr(args, "x") else None
            names = TOOLS[capability].operations
            operations = tuple(
                Operation(
                    checkpoint.action_id if len(names) == 1 else f"{checkpoint.action_id}/{index}",
                    name, args.control, point if name not in {"ui.type", "ui.key"} else None,
                    self._goal.text_slots[text_slot] if name == "ui.type" else None,
                    getattr(args, "key", None),
                )
                for index, name in enumerate(names, 1)
            )
        if not all(self._adapter.permits(self._snapshot, self._goal, op, require_focus=index == 0)
                   for index, op in enumerate(operations)):
            self._log.append("refused:local-preflight")
            if self._adapter.block_on_refusal:
                self._settle("BLOCKED")
            return
        self._intent = _Intent(checkpoint, self.version.goal_revision, self._snapshot, operations)
        self._send_next()

    def _record(self, action_id, status):
        self._ledger[action_id] = status
        self._transitions.append((action_id, status))

    def _send_next(self):
        intent = self._intent
        operation = intent.operations[intent.index]
        if self._stop.is_set() or self._hold or intent.goal_revision != self.version.goal_revision:
            self._settle("BLOCKED")
            return
        if (intent.snapshot != self._snapshot or not self._adapter.permits(intent.snapshot, self._goal, operation)
                or operation.action_id in self._ledger):
            self._settle("BLOCKED")
            return
        self._record(operation.action_id, "claimed")
        try:
            self._adapter.send(operation)
        except Exception:
            self._record(operation.action_id, "unknown")
            self._settle("UNKNOWN")
            return
        intent.deadline = self._clock() + self._timeout
        self._record(operation.action_id, "sent")
        self._bump()

    def _settle(self, fault=None):
        self._intent = None
        if fault is not None:
            self._adapter.cancel()
            self._fault = fault
        self._bump()

    def _expire(self, now):
        action_id = self.inflight_id
        if action_id is not None and now >= self._intent.deadline:
            self._record(action_id, "unknown")
            self._settle("UNKNOWN")

    def _receipt(self, receipt):
        if receipt.action_id != self.inflight_id:
            return
        intent = self._intent
        operation = intent.operations[intent.index]
        if receipt.status == "failed":
            self._record(receipt.action_id, "failed")
            self._settle("BLOCKED")
            return
        verified = False
        if receipt.status == "ack":
            try:
                verified = self._adapter.verify(intent.checkpoint.step.verifier_id, operation)
            except Exception:
                pass
        if not verified:
            self._record(receipt.action_id, "unknown")
            self._settle("UNKNOWN")
            return
        self._record(receipt.action_id, "verified")
        intent.deadline = None
        intent.index += 1
        if intent.index == len(intent.operations):
            self._history.append(intent.checkpoint)
            self._verified.add(intent.checkpoint.action_id)
            if self._current() is None and self.version.goal_revision == intent.goal_revision:
                final = self._adapter.final_readback(self._goal)
                if final is False:
                    self._settle("UNKNOWN")
                    return
                self._confirmed = final is True
            self._settle()
        else:
            self._bump()
