"""Opt-in, read-only, one-step advice for the procedural-memory pilot.

A trusted caller loads one approved, project-local snapshot per arm. It owns
the authoritative source ledger and must propagate withdrawals, also across
processes/restarts. It freshly binds intent and postcondition to a target and
checks permissions, deadline and both ledgers under its own dispatch lock.
No return value authorizes input. Only hint may reach the policy. All other
fields are evaluator metadata. No adapter, model or platform is started here.
"""

from __future__ import annotations

from dataclasses import dataclass, field, replace
from hashlib import sha256
import json
from threading import Event
from types import MappingProxyType
from uuid import uuid4

from .induction import Rule
from .symbols import STATES, assert_id


Ref = tuple[str, str]
_MODES = ("off", "shadow", "guard", "program", "joint")
_OPERATIONS = frozenset(("focus", "open", "invoke"))


def _digest(parts) -> str:
    return sha256(json.dumps(parts, separators=(",", ":")).encode()).hexdigest()[:32]


def _ref(rule: Rule) -> Ref:
    return rule.id, rule.version


@dataclass(frozen=True, slots=True)
class HostFacts:
    """Current host attestations; no selectors, task identifiers or typed values.

    binding changes on request, scope, content, mapping or permission revision.
    frame is the current observation revision. Host must re-read the actual
    state before recheck, including after a wait. allowed names only operations
    whose precise effect, side effects and readback have been bound locally.
    Keep this approved scope stable throughout a wait, even when individual
    controls are temporarily disabled. fresh also attests the host deadline.
    """

    intent: str
    family: str
    target: str
    binding: str
    frame: str
    model: str
    tools: str
    state: str
    allowed: frozenset[str]
    ledger_clear: bool
    target_bound: bool
    inputs_complete: bool
    can_verify: bool
    authorized: bool
    fresh: bool


@dataclass(frozen=True, slots=True)
class Decision:
    """Diagnostics identify an opportunity, never adoption or execution."""

    kind: str
    reason: str
    guards: tuple[Ref, ...] = ()
    triggered: tuple[Ref, ...] = ()
    candidates: tuple[Ref, ...] = ()
    selected: Ref | None = None
    hint: str = ""
    operation: str | None = None
    effect: str | None = None
    snapshot: str | None = None
    queried: bool = False
    shadow_kind: str | None = None
    wait_for: str | None = None
    _wait_subject: str | None = field(default=None, repr=False)
    _wait_frames: tuple[str, ...] = field(default=(), repr=False)
    _context: str | None = field(default=None, repr=False)
    _guards_only: bool = field(default=False, repr=False)

    @property
    def hint_bytes(self) -> int:
        return len(self.hint.encode("utf-8"))


class Shelf:
    """One immutable publication with a one-way withdrawal latch.

    The approved set must come from independent review. Do not infer it from
    loaded drafts. Rebuilding after a withdrawal needs a new reviewed batch,
    including regenerated schemas, indexes and value estimates. Bind every
    schema to the separately approved receiving family. For held-out evaluation
    also require schemas_only and independently audit the source manifest.
    """

    __slots__ = ("_guards", "_steps", "_sources", "_versions", "_snapshot", "_revoked", "_schema_target")

    def __init__(
        self,
        rules: tuple[Rule, ...],
        approved: frozenset[Ref],
        *,
        schema_target: str | None = None,
        schemas_only: bool = False,
    ):
        if type(schemas_only) is not bool or (schemas_only and schema_target is None):
            raise ValueError("transfer requires a target family")
        if schema_target is not None:
            assert_id(schema_target)
        if type(rules) is not tuple or type(approved) is not frozenset:
            raise ValueError("expected immutable rules and approval keys")
        guards, steps = {}, {}
        versions = set()
        schema_builds = set()
        ids = set()
        for rule in rules:
            if type(rule) is not Rule or rule.kind not in ("step", "guard"):
                raise ValueError("only reviewed steps and guards can be scheduled")
            rule.check()
            if rule.family is None:
                if schema_target is None:
                    raise ValueError("unbound schema")
                if rule.held_out != (schema_target,):
                    raise ValueError("schema bound to a different fold")
                schema_builds.add((rule.manifest, rule.evidence))
                if len(schema_builds) > 1:
                    raise ValueError("mixed schema builds")
            if rule.family is not None and (schemas_only or schema_target not in (None, rule.family)):
                raise ValueError("local rule outside target scope")
            if rule.id in ids or _ref(rule) not in approved:
                raise ValueError("duplicate or unapproved rule")
            ids.add(rule.id)
            versions.add((rule.model, rule.tools))
            index = guards if rule.kind == "guard" else steps
            index.setdefault((rule.intent, rule.family), []).append(replace(rule))
        if len(approved) != len(ids) or len(versions) > 1:
            raise ValueError("approval or capability mismatch")
        self._guards = MappingProxyType({k: tuple(sorted(v, key=_ref)) for k, v in guards.items()})
        # Rank by exact scope, then canonical ID. A source list includes near
        # duplicates for withdrawal and must never be counted as independent votes.
        self._steps = MappingProxyType({k: tuple(sorted(v, key=_ref)) for k, v in steps.items()})
        self._sources = frozenset(source for r in rules for source in r.sources)
        self._versions = frozenset(versions)
        self._schema_target = schema_target
        self._snapshot = _digest((schema_target, schemas_only, sorted(approved)))
        self._revoked = Event()

    @property
    def snapshot(self) -> str:
        return self._snapshot

    @property
    def revoked(self) -> bool:
        return self._revoked.is_set()

    def withdraw(self, source: str) -> bool:
        if assert_id(source) not in self._sources:
            return False
        self._revoked.set()
        return True


def _gate(facts: HostFacts) -> Decision | None:
    # Mandatory conditions remain in force even with no optional memory.
    if type(facts) is not HostFacts or facts.ledger_clear is not True:
        return Decision("RECONCILE", "unresolved")
    if facts.authorized is not True or facts.target_bound is not True or facts.fresh is not True:
        return Decision("STOP", "target_or_permission")
    if facts.inputs_complete is not True:
        return Decision("ASK", "missing_input")
    if facts.can_verify is not True:
        return Decision("STOP", "no_readback")
    try:
        for key in (facts.intent, facts.family, facts.target, facts.binding, facts.frame, facts.model, facts.tools):
            if type(key) is not str:
                return Decision("STOP", "invalid_binding")
            assert_id(key)
    except ValueError:
        return Decision("STOP", "invalid_binding")
    if type(facts.allowed) is not frozenset or not facts.allowed <= _OPERATIONS:
        return Decision("STOP", "invalid_scope")
    if type(facts.state) is not str or facts.state not in STATES:
        return Decision("STOP", "invalid_state")
    return None


@dataclass(frozen=True, slots=True)
class DispatchAdvisor:
    """One experimental policy configuration; product switches are unrelated."""

    mode: str = "off"
    shelf: Shelf | None = None
    max_candidates: int = 3
    max_bytes: int = 64
    _instance: str = field(default_factory=lambda: uuid4().hex, init=False, repr=False)

    def __post_init__(self):
        if type(self.mode) is not str or self.mode not in _MODES:
            raise ValueError("unsupported advice mode")
        if type(self.max_candidates) is not int or not 0 <= self.max_candidates <= 20:
            raise ValueError("invalid candidate budget")
        if type(self.max_bytes) is not int or self.max_bytes < 0:
            raise ValueError("invalid hint budget")
        if self.mode == "off":
            if self.shelf is not None:
                raise ValueError("off requires an empty arm without a shelf")
        elif type(self.shelf) is not Shelf:
            raise ValueError("active modes require a frozen shelf")
        elif (self.mode == "guard" and self.shelf._steps) or (self.mode == "program" and self.shelf._guards):
            raise ValueError("arm loaded disallowed rules")

    def guard_advice(self, facts: HostFacts) -> Decision:
        """Look up all optional restrictions independently of the step budget."""
        return self._query(facts, guards_only=True)

    def suggest(self, facts: HostFacts) -> Decision:
        return self._query(facts, guards_only=False)

    def recheck(self, previous: Decision, facts: HostFacts) -> Decision:
        """Repeat the same query under fresh host evidence. Never swap advice."""
        problem = _gate(facts)
        if problem:
            return problem
        if self.mode in ("off", "program") and previous == Decision("HANDOFF", "disabled"):
            return Decision("HANDOFF", "disabled")
        if type(previous) is not Decision or previous._context is None:
            return Decision("STOP", "no_live_advice")
        current = self._query(facts, guards_only=previous._guards_only)
        if self.mode == "shadow" and previous.kind == "HANDOFF" and previous.reason == "shadow":
            return current
        if current == previous or current.kind in ("STOP", "RECONCILE"):
            return current
        return Decision("STOP", "changed", queried=current.queried, snapshot=current.snapshot)

    def _subject(self, facts: HostFacts) -> str:
        return _digest(
            (
                self._instance,
                facts.binding,
                facts.target,
                facts.intent,
                facts.family,
                facts.model,
                facts.tools,
                sorted(facts.allowed),
            )
        )

    def resume(self, wait: Decision, facts: HostFacts) -> Decision:
        """Continue a held guard across frames; never infer valid from silence.

        Host carries only the most recent token in a single chain until
        explicit validation or stop. It enforces chronological observations,
        remaining steps and the original deadline. Reused frames are rejected.
        """
        problem = _gate(facts)
        if problem:
            return problem
        if (
            type(wait) is not Decision
            or wait.kind != "REOBSERVE"
            or wait.wait_for != "valid"
            or wait._wait_subject != self._subject(facts)
            or not wait._wait_frames
            or facts.frame in wait._wait_frames
        ):
            return Decision("STOP", "stale_wait")
        if facts.state == "valid":
            return self._query(facts, guards_only=wait._guards_only)
        # Do not load steps while waiting. Retain the caller's original
        # guard-only restriction if another observation is needed.
        current = self.guard_advice(facts)
        if current.kind == "STOP":
            return current
        if facts.state == "invalid":
            return replace(current, kind="STOP", reason="invalid_after_wait")
        return replace(
            current,
            kind="REOBSERVE",
            reason="await_validation",
            wait_for="valid",
            _wait_subject=wait._wait_subject,
            _wait_frames=(*wait._wait_frames, facts.frame),
            _guards_only=wait._guards_only,
        )

    def _query(self, facts: HostFacts, *, guards_only: bool) -> Decision:
        problem = _gate(facts)
        if problem:
            return problem
        shelf = self.shelf
        if shelf is None or (guards_only and self.mode == "program"):
            return Decision("HANDOFF", "disabled")
        context = _digest(
            (
                self._instance,
                facts.binding,
                facts.target,
                facts.frame,
                facts.intent,
                facts.family,
                facts.model,
                facts.tools,
                facts.state,
                sorted(facts.allowed),
                guards_only,
            )
        )
        if shelf.revoked:
            result = Decision("STOP", "withdrawn")
        elif shelf._schema_target is not None and facts.family != shelf._schema_target:
            result = Decision("STOP", "wrong_family")
        elif shelf._versions and (facts.model, facts.tools) not in shelf._versions:
            result = Decision("STOP", "reevaluate")
        else:
            result = self._match(shelf, facts, guards_only)
            if shelf.revoked:
                result = Decision("STOP", "withdrawn", queried=True)
        if self.mode == "shadow":
            # Keep audit counts without exposing a veto, step or hint to policy.
            result = replace(
                result,
                kind="HANDOFF",
                reason="shadow",
                selected=None,
                hint="",
                operation=None,
                effect=None,
                shadow_kind=result.kind,
            )
        elif result.kind == "REOBSERVE" and result.triggered:
            result = replace(result, wait_for="valid", _wait_subject=self._subject(facts), _wait_frames=(facts.frame,))
        return replace(result, snapshot=shelf.snapshot, _context=context, _guards_only=guards_only)

    def _match(self, shelf: Shelf, facts: HostFacts, guards_only: bool) -> Decision:
        keys = ((facts.intent, facts.family), (facts.intent, None))
        guards = () if self.mode == "program" else tuple(r for k in keys for r in shelf._guards.get(k, ()))
        available = tuple(map(_ref, guards))
        # Induction only derives restrictions from a refused invocation.
        # Never turn that into a veto on focusing or opening an object.
        triggered = tuple(_ref(r) for r in guards if "invoke" in facts.allowed and r.condition == facts.state)
        if triggered:
            kind = "STOP" if facts.state == "invalid" else "REOBSERVE"
            return Decision(kind, "guard", available, triggered, queried=True)
        if facts.state == "unknown":
            return Decision("REOBSERVE", "missing_state", available, queried=True)
        if guards_only or self.mode == "guard":
            return Decision("HANDOFF", "guards_only", available, queried=True)
        if not self.max_candidates:
            return Decision("HANDOFF", "candidate_budget", available, queried=True)
        # Scan applicable operations before truncating. A low budget must not
        # hide conflicting effects. Prefer local evidence to an equivalent schema.
        eligible = [
            r
            for k in keys
            for r in shelf._steps.get(k, ())
            if r.condition == facts.state and r.operation in facts.allowed
        ]
        if not eligible:
            return Decision("HANDOFF", "no_step", available, queried=True)
        candidates = tuple(map(_ref, eligible[: self.max_candidates]))
        if len({(r.operation, r.effect) for r in eligible}) > 1:
            return Decision("ASK", "ambiguous", available, candidates=candidates, queried=True)
        top = eligible[0]
        hint = f"{top.operation} -> {top.effect}"
        if len(hint.encode("utf-8")) > self.max_bytes:
            return Decision("HANDOFF", "hint_budget", available, candidates=candidates, queried=True)
        return Decision(
            "PROPOSE",
            "reviewed",
            available,
            candidates=candidates,
            selected=_ref(top),
            hint=hint,
            operation=top.operation,
            effect=top.effect,
            queried=True,
        )
