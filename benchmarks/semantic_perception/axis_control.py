"""Read explicit signed movement and conditional key permissions.

This is a predicate, not an input driver. The caller verifies observation
freshness, physical limits, identity, outstanding instructions and model
approval. A previous approval is never evidence that a hold may continue.
"""

from __future__ import annotations

import re
from unicodedata import normalize

_KEY = r"(?P<key>[a-z0-9][a-z0-9_]{0,23})"
_PRESS = r"(?P<verb>press|tap)"
_MOVE = r"(?P<verb>press and hold|hold down|hold|press|tap)"
_DOWN = r"lower|descend|move down|go down"
_UP = r"raise|lift|ascend|rise|move up|go up"
_DIRECT = re.compile(rf"{_MOVE} (?:the )?{_KEY}(?: key)? to (?P<direction>{_DOWN}|{_UP})", re.I)
_BARE = re.compile(rf"{_KEY} (?P<direction>lowers|descends|moves down|raises|lifts|ascends|moves up)", re.I)
_PHRASE = r"[^\W\d_][\w-]*(?: [\w-]+){0,4}"
_LOCATION = rf"(?:over|above|at|inside|into) (?:the |a |an )?(?P<destination>{_PHRASE})"
_LET_GO = rf"{_PRESS} (?:the )?{_KEY}(?: key)? to (?:release|drop|let go)"
_RELEASE = (
    re.compile(rf"(?:{_DOWN}) {_LOCATION},? (?:and |then |and then ){_LET_GO}", re.I),
    re.compile(rf"{_LET_GO} (?:when|once) lowered {_LOCATION}", re.I),
)
_SIGNAL = (
    rf"(?:the |a |an )?(?P<indicator>{_PHRASE}) "
    rf"(?P<condition>turns|becomes|changes to|is|shows|displays|reads) (?P<required>{_PHRASE})"
)
_TAKE = rf"{_PRESS} (?:the )?{_KEY}(?: key)?(?P<effect> to (?:pick up|grab|grasp|take|close|capture))?"
_ACQUIRE = (
    re.compile(rf"{_TAKE} (?:when|once) {_SIGNAL}", re.I),
    re.compile(rf"(?:when|once) {_SIGNAL}, {_TAKE}", re.I),
)
_AMBIGUOUS = re.compile(
    r"\b(?:anywhere|anything|whatever|something|somewhere|either|other|any|then|or|and|but|first|only|"
    r"always|never|not|avoid|no|cannot|unless|while|until|if|after|before|when|except|instead|without|"
    r"it|this|that|where|which|once|twice|again|with|for|to|than|is|turns|becomes)\b|n['’]t\b",
    re.I,
)
_ACTION = re.compile(
    r"\b(?:hold|holding|press|tap|push|lift|lower|raise|ascend|descend|release|drop|pick up|grab|grasp)\b", re.I
)
_UNNAMED = re.compile(r"\b(?:press|tap|hold|hold down) (?:a|an|any|some|the|your) (?:key|button)\b", re.I)
_PROHIBITION = re.compile(
    r"(?:\b(?:no|not|never|avoid|without|cannot)\b|n['’]t\b).*\b(?:key(?:s|board)?|buttons?|controls?|inputs?)\b",
    re.I,
)
_GUARD = re.compile(
    r"^(?:on|when|if|once|only|before|after|unless|while|until|during|except|wait|pause)\b"
    r"|\b(?:wait|unless|until|whenever|provided|if|when|while|except)\b",
    re.I,
)


def _normalize(text):
    return " ".join(normalize("NFKC", text).split())


def _name(text):
    return _normalize(text).casefold() if isinstance(text, str) else ""


def _permission(line):
    motion = _DIRECT.fullmatch(line)
    bare = _BARE.fullmatch(line)
    if motion or bare:
        match = motion or bare
        down = re.fullmatch(rf"{_DOWN}|lowers|descends|moves down", match["direction"], re.I)
        mode = "unknown" if bare else "hold" if "hold" in _name(motion["verb"]) else "press"
        return ("lower" if down else "raise"), dict(key=match["key"], mode=mode)
    for pattern in _RELEASE:
        if match := pattern.fullmatch(line):
            destination = _name(match["destination"])
            if not _AMBIGUOUS.search(destination):
                return "release", dict(key=match["key"], mode="press", destination=destination)
    for pattern in _ACQUIRE:
        if match := pattern.fullmatch(line):
            indicator, required = _name(match["indicator"]), _name(match["required"])
            if not _AMBIGUOUS.search(indicator + " " + required):
                return "acquire", dict(
                    key=match["key"],
                    mode="press",
                    indicator=indicator,
                    required=required,
                    transition=_name(match["condition"]) in ("turns", "becomes", "changes to"),
                    explicit=bool(match["effect"]),
                )
    return None


def extract(instructions):
    """Return a complete quoted protocol, including guards requiring external clearance.

    A key named without an actuation verb documents a capability but grants
    neither a tap nor a hold. A bare conditional press is paired with the
    release only if the same key is explicitly used for both.
    """
    if not isinstance(instructions, str) or len(instructions) > 32768:
        return None
    permissions, others, guards = {}, [], []
    for match in re.finditer(r"[^.!?;\r\n]+[.!?;]*", instructions):
        quote = match[0].strip()
        line = re.sub(r"^please ", "", _normalize(quote.rstrip(".!?;")), flags=re.I)
        if not line:
            continue
        if _UNNAMED.search(line) or _PROHIBITION.search(line):
            return None
        parsed = _permission(line)
        if parsed:
            operation, rule = parsed
            if (
                operation in permissions
                or "?" in quote
                or _AMBIGUOUS.search(rule["key"])
                or _name(rule["key"])
                in (
                    "key",
                    "button",
                    "some",
                    "the",
                    "them",
                )
            ):
                return None
            permissions[operation] = dict(rule, quote=quote)
        else:
            others.append(line)
            if _GUARD.search(line):
                guards.append(quote)
            elif _ACTION.search(line):
                return None
    if permissions.keys() != {"lower", "raise", "acquire", "release"}:
        return None
    keys = {k: _name(p["key"]) for k, p in permissions.items()}
    if keys["lower"] == keys["raise"] or {keys["lower"], keys["raise"]} & {keys["acquire"], keys["release"]}:
        return None
    if not permissions["acquire"]["explicit"] and keys["acquire"] != keys["release"]:
        return None
    for line in others:
        # A separate use or qualification of a bound key is not permission
        # to choose between competing interpretations.
        # Bare lowercase prose such as an article is not itself a key binding.
        binding = _ACTION.search(line) or re.search(r"\b(?:key|use|hit|avoid|disable|never|not)\b|[/+]", line, re.I)
        if any(
            re.search(
                r"(?<![\w'’])" + re.escape(rule["key"]) + r"\b",
                line,
                0 if not binding and len(rule["key"]) == 1 and rule["key"].isupper() else re.I,
            )
            for rule in permissions.values()
        ):
            return None
    if len(guards) != len(set(guards)):
        return None
    return dict(**permissions, guards=guards, source=instructions)


def _clear(facts):
    return isinstance(facts, dict) and not any(
        facts.get(k) for k in ("ambiguous", "reset", "expired", "interrupted", "unknown")
    )


def permitted(plan, operation, evidence):
    """Check present evidence for one quoted operation. Never send or retain input.

    Common facts are fresh=True, controllable=True and holding (bool).
    clearances must map every guard quote to True, supplied by independent
    observers. Movement additionally requires within_bounds=True for that
    direction. Descent requires alignment and lowered=False. A held object
    requires a verified destination for both descent and release. Acquisition
    requires a matching indicator, including a transition where specified.
    """
    if (
        not isinstance(plan, dict)
        or plan != extract(plan.get("source"))
        or operation not in ("lower", "raise", "acquire", "release")
        or plan[operation]["mode"] == "unknown"
        or not _clear(evidence)
        or evidence.get("fresh") is not True
        or evidence.get("controllable") is not True
        or type(evidence.get("holding")) is not bool
    ):
        return False
    clearances = evidence.get("clearances", {})
    if (
        not isinstance(clearances, dict)
        or clearances.keys() != set(plan["guards"])
        or not all(v is True for v in clearances.values())
    ):
        return False
    if operation in ("lower", "raise") and evidence.get("within_bounds") is not True:
        return False
    if operation == "raise":
        return True
    if evidence.get("aligned") is not True or evidence.get("lowered") is not (operation != "lower"):
        return False
    holding = evidence["holding"]
    if operation == "acquire":
        indicator = evidence.get("indicator")
        rule = plan["acquire"]
        return (
            not holding
            and _clear(indicator)
            and _name(indicator.get("name")) == rule["indicator"]
            and _name(indicator.get("value")) == rule["required"]
            and (not rule["transition"] or indicator.get("changed") is True)
        )
    if holding:
        target = evidence.get("destination")
        return (
            _clear(target)
            and target.get("verified") is True
            and _name(target.get("name")) == plan["release"]["destination"]
        )
    return operation == "lower"
