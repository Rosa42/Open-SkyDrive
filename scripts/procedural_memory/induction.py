"""Offline, evidence-limited suggestions for review, with no publication or execution.

Only the trusted collector can attest to effects, labels and source independence.
A template ID identifies a near-duplicate *cluster*, assigned before splitting.
An origin identifies one independent run. All identifiers are opaque. Actions,
input values, screenshots, task IDs and arbitrary prompt text have no fields here.
"""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass, field
import json
from math import isfinite
from statistics import fmean

from .symbols import _id, assert_id

_GROUPS = ("stable", "mixed", "failed", "costly", "insufficient")
_EFFECTS = {"focus": "focused", "open": "opened", "invoke": "confirmed"}
_STEPS = ("idle", "valid", "ready")
_GUARDS = {"checking": ("wait", "valid"), "invalid": ("stop", "invalid")}


def _ids(*values):
    for value in values:
        if type(value) is not str:
            raise ValueError("invalid identity")
        assert_id(value)


def _set(values):
    if type(values) is not frozenset:
        raise ValueError("immutable identifier set required")
    _ids(*values)


def _score(value):
    return type(value) in (int, float) and 0 <= value <= 1


def _digest(*parts):
    return _id(json.dumps(parts, separators=(",", ":"), allow_nan=False))


@dataclass(frozen=True)
class Attempt:
    """One audited empty run of the same case and profile, numbered from 1."""

    repeat: int
    reward: float | None
    corrected: bool | None
    low_cost: bool | None
    verified: bool


def classify(attempts) -> str:
    """Three resets are a screening signal, not a capability or reliability estimate."""
    rows = tuple(attempts)
    if len(rows) != 3 or any(
        type(r) is not Attempt
        or type(r.repeat) is not int
        or r.verified is not True
        or not _score(r.reward)
        or type(r.corrected) is not bool
        or type(r.low_cost) is not bool
        for r in rows
    ):
        return "insufficient"
    if {r.repeat for r in rows} != {1, 2, 3}:
        return "insufficient"
    full = sum(r.reward == 1 for r in rows)
    if not full:
        return "failed"
    if full < 3 or any(r.corrected for r in rows):
        return "mixed"
    return "stable" if all(r.low_cost for r in rows) else "costly"


@dataclass(frozen=True)
class Source:
    """Approved out-of-test evidence or a sealed first-round record.

    transfer_ok additionally attests that the record is free of pilot, Lite,
    mixed-app, external demonstration and unknown lineage for transfer.
    """

    origin: str
    family: str
    template: str
    stage: str
    transfer_ok: bool = False

    def __post_init__(self):
        _ids(self.origin, self.family, self.template)
        if self.stage not in ("demo", "first") or type(self.transfer_ok) is not bool:
            raise ValueError("unsupported provenance")


@dataclass(frozen=True)
class Scope:
    """Trusted manifest. A nonempty held_out means schema-only output.

    Include all excluded template clusters even when no corresponding raw row
    was imported. Revoked sources never count, including after reconstruction.
    The trusted collector attests to coverage of all reviewed fragments. Pin
    expected_evidence to the approved build for strict reconstruction checks.
    """

    stage: str
    approved: frozenset[Source]
    held_out: frozenset[str] = frozenset()
    excluded_templates: frozenset[str] = frozenset()
    revoked: frozenset[str] = frozenset()
    expected_evidence: str | None = None

    def __post_init__(self):
        if self.stage not in ("demo", "first") or type(self.approved) is not frozenset:
            raise ValueError("immutable source list and experiment stage required")
        for values in (self.held_out, self.excluded_templates, self.revoked):
            _set(values)
        if len(self.held_out) > 1:
            raise ValueError("one held-out family per build")
        if self.expected_evidence is not None:
            _ids(self.expected_evidence)
        if any(type(s) is not Source or s.stage != self.stage for s in self.approved):
            raise ValueError("mixed stage")
        if len({s.origin for s in self.approved}) != len(self.approved):
            raise ValueError("origin has conflicting provenance")


@dataclass(frozen=True)
class Fragment:
    """One verified local effect, independent of the official terminal score.

    verified binds the action and its readback to the same object, inputs and
    intent. unchanged extends that check across a retry. after_valid means a
    subsequent verified success after explicit validation, not a timer.
    """

    source: Source
    intent: str
    condition: str
    operation: str
    outcome: str
    verified: bool
    unchanged: bool = False
    after_valid: bool = False

    def __post_init__(self):
        _ids(self.intent)
        if (
            type(self.source) is not Source
            or self.condition not in (*_STEPS, *_GUARDS)
            or type(self.operation) is not str
            or self.operation not in _EFFECTS
            or self.outcome not in (_EFFECTS[self.operation], "failed", "unknown", "validation_refused")
            or any(type(flag) is not bool for flag in (self.verified, self.unchanged, self.after_valid))
        ):
            raise ValueError("invalid transition")
        if self.outcome == "validation_refused" and self.operation != "invoke":
            raise ValueError("invalid validation refusal")
        if self.after_valid and not (self.condition == "checking" and self.outcome == "validation_refused"):
            raise ValueError("invalid recovery")


@dataclass(frozen=True)
class Rule:
    """Immutable hypothesis. A content digest is not a release or a signature.

    family=None identifies a schema that must be rebound by the target. A
    lesson is a diagnostic only and must never be dispatched or used as a guard.
    sources retains provenance for withdrawal, not a count of independent votes.
    manifest and evidence bind this rule to the entire source-only build.
    They are reviewer metadata and must not be exposed to the action policy.
    """

    intent: str
    kind: str
    condition: str
    operation: str
    effect: str
    sources: tuple[str, ...]
    family: str | None
    model: str
    tools: str
    manifest: str
    evidence: str
    held_out: tuple[str, ...] = ()
    id: str = field(init=False)
    version: str = field(init=False)

    def _identity(self):
        _ids(self.intent, self.model, self.tools, self.manifest, self.evidence)
        if type(self.held_out) is not tuple or len(self.held_out) != int(self.family is None):
            raise ValueError("schema requires one held-out target, local rules require none")
        _ids(*self.held_out)
        if self.family is not None:
            _ids(self.family)
        if type(self.sources) is not tuple or len(self.sources) < (3 if self.family is None else 2):
            raise ValueError("insufficient rule provenance")
        _ids(*self.sources)
        if tuple(sorted(set(self.sources))) != self.sources:
            raise ValueError("expected unique sorted sources")
        semantic = (self.intent, self.kind, self.condition, self.operation, self.effect, self.family)
        if not all(type(x) is str for x in semantic[:5]) or not (
            (self.kind == "step" and self.condition in _STEPS and _EFFECTS.get(self.operation) == self.effect)
            or (self.kind == "guard" and _GUARDS.get(self.condition) == (self.operation, self.effect))
            or (
                self.kind == "lesson"
                and self.family is not None
                and self.operation in _EFFECTS
                and self.condition in (*_STEPS, *_GUARDS)
                and self.effect == "failed"
            )
        ):
            raise ValueError("invalid rule semantics")
        key = _digest("induction-v1", semantic)
        return key, _digest(
            "version-v2", key, self.model, self.tools, self.sources, self.held_out, self.manifest, self.evidence
        )

    def __post_init__(self):
        key, version = self._identity()
        object.__setattr__(self, "id", key)
        object.__setattr__(self, "version", version)

    def check(self):
        if self._identity() != (self.id, self.version):
            raise ValueError("rule content changed")


def _signal(row):
    if row.outcome == _EFFECTS[row.operation]:
        # Invocation can already succeed during validation: a counterexample
        # to a restriction, never a recommendation to bypass validation.
        return "step" if row.condition in _STEPS else "counterexample"
    if row.outcome == "validation_refused" and (row.condition == "invalid" or (row.unchanged and row.after_valid)):
        return "guard"
    return "lesson"


def induce(records, *, scope: Scope, model: str, tools: str) -> tuple[Rule, ...]:
    """Reduce a complete manifest to minimal local drafts or held-out schemas.

    Every independent family must support the same inference. A single observed
    contradiction vetoes the corresponding rule. Replaying a source or a near
    duplicate cannot increase its support. Rebuild from scratch after revocation.
    """
    _ids(model, tools)
    if type(scope) is not Scope:
        raise ValueError("missing scope")
    blocked = set(scope.excluded_templates)
    if scope.held_out:
        blocked.update(s.template for s in scope.approved if s.family in scope.held_out or not s.transfer_ok)
    eligible = {s for s in scope.approved if s.template not in blocked and s.origin not in scope.revoked}
    # Bind exclusions and the effective source list. No target observations,
    # target session IDs or outcomes participate in the evidence fingerprint.
    held_out = tuple(sorted(scope.held_out))
    manifest = _digest(
        "manifest-v1",
        scope.stage,
        held_out,
        sorted(scope.excluded_templates),
        sorted(blocked),
        sorted(scope.revoked),
        sorted((s.origin, s.family, s.template, s.stage, s.transfer_ok) for s in eligible),
    )
    seen = set()
    fragments = set()
    buckets = defaultdict(lambda: defaultdict(set))
    for row in records:
        if type(row) is not Fragment or row.source not in scope.approved:
            raise ValueError("unapproved record")
        source = row.source
        if source not in eligible:
            continue
        seen.add(source)
        # Each distinct symbolic observation, including unknowns, is part of
        # the evidence. Byte-identical replays of one origin are idempotent.
        fragments.add(
            (
                source.origin,
                row.intent,
                row.condition,
                row.operation,
                row.outcome,
                row.verified,
                row.unchanged,
                row.after_valid,
            )
        )
        if not row.verified or row.outcome == "unknown":
            continue
        key = row.intent, row.condition, row.operation
        buckets[key][source.family].add((source, _signal(row)))
    if seen != eligible:
        raise ValueError("missing approved evidence")
    evidence = _digest("fragments-v1", sorted(fragments))
    if scope.expected_evidence is not None and scope.expected_evidence != evidence:
        raise ValueError("changed approved evidence")

    rules = []
    for (intent, condition, operation), families in buckets.items():
        # The same template in different families is not independent evidence.
        # Exclude it from support, but never hide a contradicting observation.
        owners = defaultdict(set)
        for family, items in families.items():
            for source, _ in items:
                owners[source.template].add(family)
        locals_ = []
        for family, items in families.items():
            signals = {vote for _, vote in items}
            templates = {s.template for s, _ in items if not scope.held_out or len(owners[s.template]) == 1}
            if len(templates) < 2 or len(signals) != 1 or "counterexample" in signals:
                continue
            kind = next(iter(signals))
            if kind == "guard":
                op, effect = _GUARDS[condition]
            else:
                op = operation
                effect = _EFFECTS[operation] if kind == "step" else "failed"
            origins = tuple(sorted({s.origin for s, _ in items}))
            locals_.append(Rule(intent, kind, condition, op, effect, origins, family, model, tools, manifest, evidence))

        if not scope.held_out:
            rules.extend(locals_)
        elif len(locals_) == len(families) >= 3 and len({r.kind for r in locals_}) == 1:
            agreed = locals_[0]
            if agreed.kind != "lesson":
                origins = tuple(sorted(origin for r in locals_ for origin in r.sources))
                rules.append(
                    Rule(
                        intent,
                        agreed.kind,
                        condition,
                        agreed.operation,
                        agreed.effect,
                        origins,
                        None,
                        model,
                        tools,
                        manifest,
                        evidence,
                        held_out,
                    )
                )
    return tuple(sorted(rules, key=lambda r: r.id))


@dataclass(frozen=True)
class Pair:
    """Trusted matched task outcomes differing by exactly one reviewed version.

    Costs use the same predetermined unit across a comparison. For a step
    added to guards, both sides retain the same guards and mandatory checks.
    """

    trial: str
    version: str
    baseline: float | None
    candidate: float | None
    baseline_corrected: bool | None
    candidate_corrected: bool | None
    baseline_cost: float | None
    candidate_cost: float | None
    verified: bool
    serious_error: bool | None

    def __post_init__(self):
        _ids(self.trial, self.version)


@dataclass(frozen=True)
class Value:
    status: str
    reason: str
    pairs: int = 0
    gain_pp: float | None = None
    first_pp: float | None = None
    cost_delta: float | None = None


def assess(
    rule: Rule,
    pairs,
    *,
    planned: frozenset[str],
    group: str,
    model: str,
    tools: str,
    revoked: frozenset[str] = frozenset(),
) -> Value:
    """Prioritize optional drafts only. Never approve, execute or weaken a safety rule.

    The caller supplies audited independent paired trials including every miss.
    No inferred benefit from usage. The experiment's uncertainty and release
    requirements remain separate from this local triage.
    """
    if type(rule) is not Rule or group not in _GROUPS:
        raise ValueError("invalid assessment")
    rule.check()
    _ids(model, tools)
    _set(planned)
    _set(revoked)
    if revoked.intersection(rule.sources):
        return Value("revoked", "source_withdrawn")
    if (rule.model, rule.tools) != (model, tools):
        return Value("stale", "profile_changed")
    if planned.intersection(rule.sources):
        raise ValueError("evaluation reused a training origin")

    rows = tuple(pairs)
    if any(type(p) is not Pair or p.version != rule.version for p in rows):
        raise ValueError("unbound comparison")
    trials = {p.trial for p in rows}
    if len(trials) != len(rows) or not trials <= planned:
        raise ValueError("repeated or unplanned pair")
    if any(p.serious_error is True for p in rows):
        return Value("quarantine", "serious_error")
    if not planned or trials != planned:
        return Value("review", "incomplete")
    if any(
        p.verified is not True
        or p.serious_error is not False
        or not _score(p.baseline)
        or not _score(p.candidate)
        or type(p.baseline_corrected) is not bool
        or type(p.candidate_corrected) is not bool
        or any(type(x) not in (int, float) or not isfinite(x) or x < 0 for x in (p.baseline_cost, p.candidate_cost))
        for p in rows
    ):
        return Value("review", "unverified")

    gain = 100 * fmean(p.candidate - p.baseline for p in rows)
    first = 100 * fmean(
        (p.candidate == 1 and not p.candidate_corrected) - (p.baseline == 1 and not p.baseline_corrected) for p in rows
    )
    cost = fmean(p.candidate_cost - p.baseline_cost for p in rows)
    if rule.kind == "lesson":
        status, reason = "review", "diagnostic_only"
    elif gain < 0 or first < 0:
        status, reason = "retire", "regression"
    elif group == "insufficient" or len(rows) < 2:
        status, reason = "review", "insufficient"
    elif group == "stable" and (first > 0 or gain > 0 or cost < 0):
        status, reason = "review", "recalibrate"
    elif group == "stable":
        status, reason = "stats_only", "low_need"
    elif first > 0:
        status, reason = "retain", "first_attempt"
    elif cost < 0:
        status, reason = "retain", "efficiency"
    elif gain > 0:
        status, reason = "review", "reward_only"
    else:
        status, reason = "retire", "no_increment"
    return Value(status, reason, len(rows), gain, first, cost)
