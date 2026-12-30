"""Screen evidence checks for untrusted planner proposals.

Call before menu selection and again against the latest observation. A pass
only establishes local evidence, not permission, freshness or action success.
"""

from __future__ import annotations

import re
import unicodedata


_QUOTES = re.compile(r"""(?<!\w)'([^']+)'(?!\w)|"([^"]+)"|“([^”]+)”|‘([^’]+)’|「([^」]+)」|\x60([^\x60]+)\x60""")
_SHELL = re.compile(
    r"\b(?:settings?|preferences|configuration|setup|set up|restart|reboot|relaunch|reload|refresh|"
    r"retry|reset|quit|exit|start over|play again|try again|run again|change mode)\b"
    r"|设置|配置|重启|重新开始|重试|刷新|重置|退出",
    re.I,
)
_START = re.compile(r"\b(?:start|begin|launch)\b|开始|启动", re.I)
_NARRATIVE = re.compile(r"\s+(?:in order to|so that|then|to|for|because|until)\s+|以便|然后|从而", re.I)
_GENERIC = re.compile(
    r"(?:button|control|option|field|icon|link|item|target|object|input|click|select|press|choose|tap|"
    r"move|drag|type|follow|the|on|a|an|按钮|控件|选项|图标|点击|选择|拖动|跟随)"
)
_NAMED_CONTROL = re.compile(
    r"^\s*(?:click|select|choose|press|tap)\s+(?:on\s+)?(?:the\s+)?(.+?)\s+"
    r"(?:button|control|option|field|icon|link)\s*[.!]?\s*$",
    re.I,
)
_INVALID = {"ambiguous", "missing", "lost", "disappeared", "reappeared"}


def _norm(text):
    if not isinstance(text, str):
        return ""
    text = unicodedata.normalize("NFKC", text).casefold().strip()
    # Keep symbolic controls distinct. Single Han characters have no word boundaries.
    return " ".join(re.findall(r"[\u3400-\u9fff]|[^\W_\u3400-\u9fff]+|[+−=<>%]", text)) or text


def _box(obj):
    box = obj.get("box")
    if isinstance(box, (list, tuple)) and len(box) == 4 and all(type(x) in (int, float) for x in box):
        x, y, r, b = box
        if x < r and y < b:
            return box
    return None


def _centered_child(parent, item):
    """A label elsewhere in a panel is not proof at the proposed click site."""
    child = _box(item)
    if not parent or not child or item.get("status") in _INVALID:
        return False
    x, y, r, b = parent
    l, t, u, v = child
    return x <= l <= (x + r) / 2 < u <= r and y <= t <= (y + b) / 2 < v <= b


def _local_names(target, objects):
    """Direct OCR outranks inferred captions. Never borrow peer or banner text."""
    direct = _norm(target.get("text"))
    rows = [_norm(row.get("text")) for row in target.get("text_rows", ()) if isinstance(row, dict)]
    rows = [name for name in rows if name]
    if direct and direct != " ".join(rows):
        return {direct}
    if rows:
        return {*rows, " ".join(rows)}
    box = _box(target)
    nested = {
        text for obj in objects if obj is not target and (text := _norm(obj.get("text"))) and _centered_child(box, obj)
    }
    if nested:
        return nested if len(nested) == 1 else set()
    label = _norm(target.get("label"))
    return {label} if label and not _GENERIC.fullmatch(label.replace(" ", "")) else set()


def _mentioned(names, description):
    claim = _NAMED_CONTROL.fullmatch(description)
    if claim:
        return _norm(claim[1]) in names
    phrase = " " + _norm(description) + " "
    return any(f" {s} " in phrase and not _GENERIC.fullmatch(s.replace(" ", "")) for s in names)


def reject_reason(action, observation, instructions):
    """Return a rejection reason or None. Never modify, select, or execute an action.

    Only for the untrusted planner menu. Independently grounded key bindings
    and time references use their own checks. Preserve the observe option.
    """
    op = action.get("op")
    if op in ("observe", "release"):
        return None
    if op == "press":
        return "unbound_key"
    if op not in ("click", "move", "type", "follow", "drag"):
        return "unknown_operation"
    if not instructions or observation.get("phase") == "baseline" or observation.get("reset"):
        return "no_context"
    description = action.get("description")
    if not isinstance(description, str) or not description.strip():
        return "missing_description"
    description = unicodedata.normalize("NFKC", description)
    literal = ""
    if op == "type":
        value = action.get("value")
        if not isinstance(value, str) or not value.strip() or value not in instructions:
            return "untrusted_literal"
        literal = _norm(value)
        # The proposed payload is not evidence of the destination's identity.
        description = _QUOTES.sub(lambda m: " " if _norm(m[0][1:-1]) == literal else m[0], description)
        description = description.replace(unicodedata.normalize("NFKC", value), " ")
    quoted = [_norm(next(part for part in m.groups() if part)) for m in _QUOTES.finditer(description)]
    quoted = [q for q in quoted if q and q != literal]
    if _SHELL.search(description) or (op == "click" and _START.search(description)):
        return "session_control"

    objects = observation.get("objects", ())
    refs = [action.get("target")]
    if op == "drag":
        refs.extend([*action.get("waypoints", ()), action.get("destination")])
    if any(type(i) is not int or i < 0 for i in refs) or len(set(refs)) != len(refs):
        return "invalid_reference"
    evidence = []
    for ref in refs:
        found = [o for o in objects if type(o.get("id")) is int and o["id"] == ref]
        if len(found) != 1 or found[0].get("status") in _INVALID:
            return "unresolved_target"
        names = _local_names(found[0], objects)
        if any(_SHELL.search(s) or _SHELL.search(s.replace(" ", "")) or _START.fullmatch(s) for s in names):
            return "session_control"
        evidence.append(names)

    if not evidence[0] or not evidence[-1]:
        return "unnamed_target"
    if quoted:
        # Quoted names must be literal evidence on the actual references.
        if len(evidence) == 1:
            return None if all(q in evidence[0] for q in quoted) else "quoted_mismatch"
        if len(quoted) == len(evidence):
            return None if all(q in names for q, names in zip(quoted, evidence)) else "path_mismatch"
        if len(quoted) == 2:
            return None if quoted[0] in evidence[0] and quoted[1] in evidence[-1] else "path_mismatch"
        return "unclear_path"
    if op == "drag":
        ends = re.split(r"\s+(?:to|onto|into)\s+|拖至|拖到|移至", description, flags=re.I)
        if len(ends) < 2 or not _mentioned(evidence[0], ends[0]) or not _mentioned(evidence[-1], ends[-1]):
            return "path_mismatch"
    elif not _mentioned(evidence[0], _NARRATIVE.split(description, maxsplit=1)[0]):
        return "description_mismatch"
    return None
