"""Portable, closed vocabulary shared by observation, mining and execution."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping
import unicodedata

STATES = ("idle", "checking", "valid", "invalid", "ready", "unknown")


def assert_id(s: str) -> str:
    if not isinstance(s, str) or not re.fullmatch("[0-9a-f]{32}", s):
        raise ValueError("invalid opaque identifier")
    return s


def _id(text):
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:32]


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def _public(s):
    return (
        isinstance(s, str)
        and 0 < len(s) <= 80
        and s == s.strip()
        and s.isprintable()
        and not re.search(
            r"[@:/\\]|[0-9]{6}|password|passwd|credential|private.key|secret|验证码|口令|密码|密钥",
            normalize(s),
        )
    )


@dataclass(frozen=True)
class Profile:
    """Explicitly reviewed public names. Never derive a profile from window text."""

    scope: str
    version: str
    goal: str
    fields: tuple[str, ...]
    buttons: tuple[str, ...]
    states: Mapping[str, str]

    def __post_init__(self):
        if (
            not isinstance(self.scope, str)
            or not re.fullmatch(r"[\w. -]{1,96}\.exe/[\w.#:-]{1,96}", self.scope)
            or self.scope != normalize(self.scope)
            or not all(isinstance(x, str) and re.fullmatch(r"[\w-][\w.-]{0,47}", x) for x in (self.version, self.goal))
        ):
            raise ValueError("profile must specify one application, class, version and goal")
        if (
            type(self.fields) is not tuple
            or type(self.buttons) is not tuple
            or not self.buttons
            or len(self.fields) + len(self.buttons) > 12
            or not isinstance(self.states, Mapping)
            or set(self.states) != set(STATES[:-1])
        ):
            raise ValueError("invalid control or state vocabulary")
        labels = self.fields + self.buttons + tuple(self.states.values())
        if not all(_public(s) for s in labels) or len(set(map(normalize, labels))) != len(labels):
            raise ValueError("unsafe or ambiguous control vocabulary")
        object.__setattr__(self, "states", MappingProxyType(dict(self.states)))

    def as_dict(self):
        return dict(
            scope=self.scope,
            version=self.version,
            goal=self.goal,
            fields=self.fields,
            buttons=self.buttons,
            states=dict(self.states),
        )

    @property
    def key(self):
        return _id(json.dumps(self.as_dict(), sort_keys=True, separators=(",", ":")))

    @classmethod
    def load(cls, path: Path):
        def strict(pairs):
            if len(dict(pairs)) != len(pairs):
                raise ValueError("duplicate configuration key")
            return dict(pairs)

        try:
            raw = Path(path).read_bytes()
            if len(raw) > 16384:
                raise ValueError
            data = json.loads(raw.decode("utf-8-sig"), object_pairs_hook=strict)
            for k in ("fields", "buttons"):
                if not isinstance(data[k], list):
                    raise ValueError
                data[k] = tuple(data[k])
            return cls(**data)
        except (KeyError, TypeError, ValueError, RecursionError):
            raise ValueError("invalid profile") from None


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

    def check(self, profile: Profile):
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
