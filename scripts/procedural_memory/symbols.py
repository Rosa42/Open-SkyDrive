"""Symbolic evidence for form workflows. No native selectors or execution authority."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
import re
from typing import Protocol

STATES = ("idle", "checking", "valid", "invalid", "ready", "unknown")


def assert_id(s: str) -> str:
    if not isinstance(s, str) or not re.fullmatch("[0-9a-f]{32}", s):
        raise ValueError("invalid opaque identifier")
    return s


def _id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


class SlotLayout(Protocol):
    """Only slot bounds are checked here. The local adapter must validate identity."""

    @property
    def fields(self) -> tuple[str, ...]: ...

    @property
    def buttons(self) -> tuple[str, ...]: ...


@dataclass(frozen=True)
class Pattern:
    kind: str
    fields: tuple[int, ...]
    button: int
    wait_for: str
    when: str

    def __post_init__(self):
        if (
            self.kind not in ("program", "guard", "recovery", "semantic")
            or type(self.fields) is not tuple
            or not all(type(i) is int and 0 <= i < 11 for i in self.fields)
            or len(self.fields) != len(set(self.fields))
            or type(self.button) is not int
            or not 0 <= self.button < 12
            or self.wait_for not in ("valid", "none")
            or self.when not in ("any", "checking", "invalid", "valid", "idle")
        ):
            raise ValueError("unrecognized operation")
        if self.kind == "guard" and (
            self.fields or (self.when, self.wait_for) not in (("checking", "valid"), ("invalid", "none"))
        ):
            raise ValueError("guard can only stop or wait for validation")

    def check(self, profile: SlotLayout):
        if self.button >= len(profile.buttons) or any(i >= len(profile.fields) for i in self.fields):
            raise ValueError("unbound slot")

    def encode(self):
        return json.dumps([self.kind, self.fields, self.button, self.wait_for, self.when], separators=(",", ":"))

    @classmethod
    def decode(cls, text):
        try:
            kind, fields, button, wait, when = json.loads(text)
            p = cls(kind, tuple(fields), button, wait, when)
            if p.encode() == text:
                return p
        except (TypeError, ValueError, RecursionError):
            pass
        raise ValueError("invalid serialized pattern")

    @property
    def key(self):
        return _id(self.encode())


@dataclass(frozen=True)
class Draft:
    profile: str
    pattern: Pattern
    sources: tuple[str, ...]

    def __post_init__(self):
        assert_id(self.profile)
        if not isinstance(self.pattern, Pattern) or type(self.sources) is not tuple or not self.sources:
            raise ValueError("missing pattern or evidence")
        if len({assert_id(s) for s in self.sources}) != len(self.sources):
            raise ValueError("duplicate sources")
