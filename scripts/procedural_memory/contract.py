"""Windows V1 form profile and backwards-compatible symbolic imports."""

from __future__ import annotations

from dataclasses import dataclass
import json
from pathlib import Path
import re
from types import MappingProxyType
from typing import Mapping
import unicodedata

from .symbols import Draft, Pattern, STATES, _id, assert_id

__all__ = ["Draft", "Pattern", "Profile", "STATES", "assert_id", "normalize"]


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
