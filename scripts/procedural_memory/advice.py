"""Public V1 advice. No models, capture, effect writer or executor on this path.

The embedding host protects the private root and verifies facts per request.
Advice is for display only. It is neither a command nor an approval.
"""

from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import re
import sqlite3
from time import time_ns

from .catalog import Catalog
from .contract import Profile, assert_id
from .selection import GuardCondition, UncertainProgram, review

API_VERSION = 1


def _now():
    return time_ns() // 1_000_000


@dataclass(frozen=True)
class Binding:
    """A host-reviewed mapping, not inferred from a window caption."""

    effect: str
    profile: Profile
    button: int
    revision: int
    require_valid: bool = True

    def __post_init__(self):
        if (
            type(self.effect) is not str
            or not re.fullmatch(r"[a-z][a-z0-9_.-]{0,63}", self.effect)
            or type(self.profile) is not Profile
            or type(self.button) is not int
            or not 0 <= self.button < len(self.profile.buttons)
            or type(self.revision) is not int
            or self.revision < 1
            or type(self.require_valid) is not bool
        ):
            raise ValueError("invalid effect binding")


@dataclass(frozen=True)
class Facts:
    """Fresh host attestations, not values recovered from history."""

    profile_key: str
    ledger_clear: bool
    target_bound: bool
    inputs_complete: bool
    fields_empty: bool
    can_verify: bool


@dataclass(frozen=True)
class Advice:
    """HANDOFF can still carry guard conditions. No outcome authorizes an action."""

    kind: str
    reason: str
    program: str | None = None
    version: int | None = None
    catalog_epoch: int | None = None
    binding_revision: int | None = None
    guards: tuple[str, ...] = ()
    guard_conditions: tuple[GuardCondition, ...] = ()


class Advisor:
    """One existing private library. No initialization, original-order fallback or dispatch."""

    def __init__(self, root: Path, *, library_id: str, bindings: tuple[Binding, ...]):
        if type(bindings) is not tuple or not all(type(b) is Binding for b in bindings):
            raise ValueError("expected reviewed bindings")
        self._bindings = bindings
        self._root = Path(root).resolve(strict=True)
        path = self._root / "catalog.sqlite"
        if path.is_symlink() or not path.is_file():
            raise ValueError("missing catalog")
        self._catalog = Catalog(path, create=False, read_only=True)
        if self._catalog.identity() != assert_id(library_id):
            raise ValueError("wrong project library")

    def suggest(self, effect: str, facts: Facts) -> Advice:
        return self._query(effect, facts, guards_only=False)

    def guard_advice(self, effect: str, facts: Facts) -> Advice:
        """Query restrictions independently, including after filling fields.

        The host must freshly check the bound state. A matching REOBSERVE
        blocks invocation until rechecked; STOP requires host intervention.
        Missing conditions never imply permission to invoke or retry.
        """
        return self._query(effect, facts, guards_only=True)

    def _query(self, effect: str, facts: Facts, *, guards_only: bool) -> Advice:
        if type(facts) is not Facts or facts.ledger_clear is not True:
            return Advice("RECONCILE", "unresolved")
        if facts.target_bound is not True:
            return Advice("STOP", "target")
        if type(effect) is not str or type(facts.profile_key) is not str:
            return Advice("HANDOFF", "unbound")
        matched = [b for b in self._bindings if b.effect == effect and b.profile.key == facts.profile_key]
        if not matched:
            return Advice("HANDOFF", "unbound")
        if len(matched) != 1:
            return Advice("ASK", "ambiguous")
        if facts.inputs_complete is not True:
            return Advice("ASK", "missing_input")
        if facts.can_verify is not True or (not guards_only and facts.fields_empty is not True):
            return Advice("HANDOFF", "unsupported")
        binding = matched[0]
        try:
            result = review(
                self._catalog,
                binding.profile,
                binding.button,
                root=self._root,
                clock=_now,
                require_valid=binding.require_valid,
                guards_only=guards_only,
            )
        except UncertainProgram:
            return Advice("STOP", "revalidate")
        except (sqlite3.Error, OSError, ValueError):
            return Advice("STOP", "unavailable")
        choice = result.choice
        if guards_only or choice.program is None:
            if guards_only:
                reason = "guards_only" if choice.rules else "no_guard"
            else:
                reason = "validation_required" if result.validation_required else "no_program"
            if not choice.rules:
                return Advice("HANDOFF", reason)
            return Advice(
                "HANDOFF",
                reason,
                catalog_epoch=choice.epoch,
                binding_revision=binding.revision,
                guards=choice.rules,
                guard_conditions=result.conditions,
            )
        return Advice(
            "PROPOSE",
            "reviewed",
            choice.program,
            choice.version,
            choice.epoch,
            binding.revision,
            choice.rules,
            result.conditions,
        )
