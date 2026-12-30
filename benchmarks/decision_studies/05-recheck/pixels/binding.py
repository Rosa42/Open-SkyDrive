"""One stream, one explicit interruption. Resolve a fact, never an action."""

from dataclasses import dataclass
from math import isfinite
import re


@dataclass(frozen=True)
class Frame:
    capture: int
    lines: tuple[tuple[str, float], ...]


def parse(frame):
    lines = []
    for raw, conf in frame.lines:
        if not isfinite(conf) or not 0.80 <= conf <= 1:
            return None
        lines.append(" ".join(raw.split()))
    if len(set(lines)) != len(lines):
        return None
    versions = [s for s in lines if re.fullmatch(r"REV [0-9]+", s)]
    flags = [s for s in lines if s in ("FIXED", "OPEN")]
    if len(versions) != 1 or len(flags) != 1:
        return None
    body = set(lines) - set(versions + flags)
    if "HIDDEN" in body:
        body.remove("HIDDEN")
        if len(body) != 3 or any(not re.fullmatch(r"NAME [A-Z]+", s) for s in body):
            return None
        return versions[0], flags[0], frozenset(s.split()[1] for s in body), None
    if len(body) != 3 or any(not re.fullmatch(r"[A-Z]+ TO [A-Z]+", s) for s in body):
        return None
    table = dict(s.split(" TO ") for s in body)
    if len(table) != 3 or len(set(table.values())) != 3:
        return None
    return versions[0], flags[0], frozenset(table.values()), table


def recover(before, after, request_time, code, mode):
    if mode not in {"reread", "contract", "assume"}:
        raise ValueError(mode)
    if not before[0].capture < before[1].capture < request_time < after[0].capture < after[1].capture:
        return None
    first, second, third, fourth = map(parse, (*before, *after))
    if not first or not third or first != second or third != fourth or first[:3] != third[:3]:
        return None
    old, new = first[3], third[3]
    if not old:
        return None
    if new:
        return new.get(code) if new == old else None
    if mode == "assume" or (mode == "contract" and third[1] == "FIXED"):
        return old.get(code)
    return None
