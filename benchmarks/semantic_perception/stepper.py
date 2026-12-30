"""One explicit numeric control pair. Return evidence, never dispatch an action.

The caller owns speech/caption agreement, control handoff and action review.
Only call readback with a proposal for which a click was actually dispatched.
"""

from __future__ import annotations

from math import isfinite
import re
from unicodedata import normalize

if __package__:
    from . import placement as ui
else:
    import placement as ui


_BLOCK = re.compile(
    r"\b(?:no|never|not|cannot|without|avoid|unless|until|if|before|after|except|instead|when|while|"
    r"then|ignore|cancel|wait|stop|pause|than|example|only|but|either|between|least|most)\b|n't\b"
)
_SIGN = r"(?:\+|-|\bplus\b|\bminus\b)"
_BUTTONS = rf"(?:the )?({_SIGN}(?: *(?:/|or|and) *{_SIGN})?)(?: (?:buttons?|controls?|keys?))?"
_OP = r"(resize|adjust|change|set|increase|decrease) (.+)"
_SCOPE = (
    re.compile(rf"(?:use|press|click|tap|select) {_BUTTONS} (?:to|for) {_OP}"),
    re.compile(rf"{_OP} (?:using|with|by pressing|by clicking) {_BUTTONS}"),
)
_NOUN = re.compile(r"[^\W\d_][\w-]*(?: [\w-]+){0,5}")


def _text(s):
    return " ".join(normalize("NFKC", s).casefold().replace("−", "-").replace("–", "-").replace("’", "'").split())


def _bare(s):
    return re.sub(r"^(?:the|a|an) ", "", s.strip())


def extract(instructions):
    """Copy only subjects of explicitly authorized signed controls."""
    if not isinstance(instructions, str) or len(instructions) > 32768:
        return None
    rules, restrictions = [], []
    for part in re.split(r"[.!;\n]", instructions):
        line = _text(part).removeprefix("please ")
        if _BLOCK.search(line) or any(c in line for c in '?"“”'):
            if re.search(r"\b(?:resize|adjust|increase|decrease)\b|(?<!\w)[+-](?!\w)|\b(?:plus|minus)\b", line):
                return None
            restrictions.append(line)
            continue
        match = _SCOPE[0].fullmatch(line)
        if match:
            buttons, verb, names = match.groups()
        elif match := _SCOPE[1].fullmatch(line):
            verb, names, buttons = match.groups()
        else:
            continue
        directions = [1 if s in ("+", "plus") else -1 for s in re.findall(_SIGN, buttons)]
        if len(set(directions)) != len(directions) or (
            verb in ("increase", "decrease") and directions != [1 if verb == "increase" else -1]
        ):
            return None
        for phrase in re.split(r",\s*(?:(?:and|or) )?|\b(?:or|and)\b", names):
            name = _bare(phrase)
            if not _NOUN.fullmatch(name) or re.search(r"\b(?:to|it|them|this|that|by|for|with)\b", name):
                return None
            rules.append(dict(subject=name, operation=verb, directions=directions))
    for rule in rules:
        if any(ui._contains(line, rule["subject"]) for line in restrictions):
            return None
    return dict(rules=rules) if 0 < len(rules) <= 16 else None


def _goal(request, owner, attribute, initial):
    """Keep a numeric instruction distinct from a single step inferred from a comparison."""
    text = _text(request)
    if _BLOCK.search(text) or len(text) > 192:
        return None
    text = re.sub(r"^(?:(?:could|would|can) you |please )+", "", text).rstrip(".!")
    relative = re.fullmatch(r"make (.+) (larger|bigger|smaller)", text)
    absolute = re.fullmatch(r"set (.+) to ([0-9]{1,6})", text)
    match = relative or absolute
    if not match:
        return None
    subject = _bare(match[1])
    if subject not in (owner, f"{owner} {attribute}", f"{attribute} of {owner}", f"{attribute} of the {owner}"):
        return None
    if relative:
        if (subject == owner or relative[2] == "bigger") and attribute != "size":
            return None
        return initial + _sign(relative[2]), True
    return int(absolute[2]), False


def _require(condition):
    if not condition:
        raise ValueError("unverified evidence")


def _number(x):
    return type(x) in (float, int) and isfinite(x)


def _header(rules, rows):
    meters = [(o, m) for o in rows if (m := ui._RATIO.search(_text(o["text"])))]
    _require(len(meters) == 1)
    meter, ratio = meters[0]
    current, maximum = int(ratio[1]), int(ratio[2])
    _require(0 <= current <= maximum and maximum > 0)
    matches = []
    for row in rows:
        label = ui._RATIO.sub("", _text(row["text"])).rstrip(" :")
        owner, _, attribute = label.rpartition(" ")
        if not owner or not attribute.isalpha() or _BLOCK.search(label):
            continue
        for rule in rules:
            subject = rule["subject"]
            if rule["operation"] == "resize" and attribute != "size":
                continue
            if subject in (owner, label, f"{attribute} of {owner}", f"{attribute} of the {owner}"):
                matches.append((row, owner, attribute, rule))
    if len(matches) == 2:
        a, b = matches
        # Separate instructions sometimes grant one direction apiece.
        if a[:3] == b[:3] and {a[3]["operation"], b[3]["operation"]} == {"increase", "decrease"}:
            matches = [(*a[:3], dict(a[3], operation="adjust", directions=[-1, 1]))]
    _require(len(matches) == 1)
    title, owner, attribute, rule = matches[0]
    a, b = title["box"], meter["box"]
    if title is not meter:
        _require(not ratio.start() and ui._adjacent_meter(a, b))
    box = [a[0], min(a[1], b[1]), b[2], max(a[3], b[3])]
    _require(not any(ui._overlap(box, o["box"]) for o in rows if o is not title and o is not meter))
    return box, title, meter, owner, attribute, rule, current, maximum


def _sign(text):
    return next((k for k, labels in zip((-1, 1), ui._DELTA) if _text(text) in labels), None)


def _buttons(layout, header, objects, rows, proof):
    controls = layout["controls"]
    pair = [c for c in controls if _sign(c.get("text") or "")]
    _require(len(pair) == 2)
    group = pair[0].get("group")
    _require(group is not None and pair == [c for c in controls if c.get("group") == group])
    a, b = [c["box"] for c in pair]
    _require(ui._box(a) and ui._box(b) and not ui._overlap(a, b) and ui._near_pair(header, a, b))
    _require(pair[0]["id"] != pair[1]["id"])
    for i in (0, 1):
        w, h = a[i + 2] - a[i], b[i + 2] - b[i]
        _require(max(w, h) <= 1.3 * min(w, h))
    steps = {}
    for control in pair:
        box, uid = control["box"], control["id"]
        _require(type(uid) is int and uid in objects and not control.get("disabled") and control.get("enabled", True))
        _require(_number(control["score"]) and 0.65 <= control["score"] <= 1)
        surface = objects[uid]
        _require(
            surface.get("status") in ("observed", "tracked")
            and not surface.get("disabled")
            and surface.get("enabled", True)
        )
        rect = surface["box"]
        _require(ui._box(rect) and all(2 * box[i] <= rect[i] + rect[i + 2] < 2 * box[i + 2] for i in (0, 1)))
        proof.append(surface)
        label = _text(control["text"])
        sign = _sign(label)
        captions = [o for o in rows if ui._at_button(o["box"], box)]
        ids = control.get("text_ids")
        _require(
            ids
            and all(type(i) is int for i in ids)
            and set(ids) <= {o["id"] for o in captions if _text(o["text"]) == label}
        )
        _require(all(_sign(o["text"]) == sign for o in captions))
        proof.extend(captions)
        steps[sign] = control
    _require(steps.keys() == {-1, 1})
    return steps


def _observe(plan, request, state, layout, previous=None):
    _require(not state.get("reset") and state.get("phase") != "baseline")
    seq, now = state["seq"], state["ms"]
    expiry = state.get("expires_ms", now)
    _require(type(seq) is int and seq >= 0 and _number(now) and _number(expiry) and 0 <= now <= expiry)
    objects = {o["id"]: o for o in state["objects"]}
    _require(len(objects) == len(state["objects"]) <= 512 and all(type(i) is int for i in objects))
    rows = [o for o in objects.values() if o.get("text")]
    _require(all(ui._box(o["box"]) and isinstance(o["text"], str) for o in rows))
    header, title, meter, owner, attribute, rule, current, maximum = _header(plan["rules"], rows)
    proof = [title, meter]
    steps = _buttons(layout, header, objects, [o for o in rows if o is not meter and o is not title], proof)
    clock = meter["evidence"]["text"]
    seen, stamp = clock["seq"], clock["ms"]
    _require(
        type(seen) is int and 0 <= seen <= seq and _number(stamp) and 0 <= stamp <= now <= stamp + ui._PANEL_TTL_MS
    )
    _require(all(clock[k] == state.get(k) for k in ("stream", "epoch") if k in clock))
    for obj in proof:
        _require(obj["status"] in ("observed", "tracked") and 0 <= obj.get("since", 0) <= seen)
        if obj.get("text"):
            evidence = obj["evidence"]
            _require(evidence["text"] == clock and "visual" not in evidence and "moving_text" not in evidence)
            _require(0.8 <= obj.get("confidence", 1) <= 1)
    site = [header, list(steps[-1]["box"]), list(steps[1]["box"])]
    source = dict(seq=seq, ms=now, stream=state.get("stream"), epoch=state.get("epoch"))
    initial = previous["initial"] if previous else current
    goal, relative = _goal(request, owner, attribute, initial) or (None, None)
    _require(goal is not None and 1 <= goal <= maximum)
    if previous:
        old = previous["source"]
        _require(previous["relative"] is relative)
        if relative:
            # The first reading fixes the reference. A successful readback
            # completes this comparison and can never authorize another click.
            _require(previous["current"] == initial and current == goal)
        _require(seen > old["seq"] and stamp > old["ms"])
        _require(all(source[key] == old[key] for key in ("stream", "epoch")))
        _require(
            (owner, attribute, maximum, goal, current)
            == (previous["owner"], previous["attribute"], previous["maximum"], previous["goal"], previous["next_value"])
        )
        for a, b in zip(previous["site"], site, strict=True):
            _require(
                all(
                    min(a[i + 2], b[i + 2]) - max(a[i], b[i]) >= 0.7 * max(a[i + 2] - a[i], b[i + 2] - b[i])
                    for i in (0, 1)
                )
            )
    direction = (goal > current) - (goal < current)
    _require(not direction or direction in rule["directions"])
    control = steps.get(direction)
    target = control["id"] if control else None
    button = list(control["box"]) if control else None
    label = control["text"] if control else ""
    reason = f"{owner} {attribute} reads {current}/{maximum}. "
    if relative:
        reason += f"The relative request implies one step from the initial reading of {initial}/{maximum} to {goal}."
    else:
        reason += f"The requested level is {goal}."
    return dict(
        value=current,
        current=current,
        goal=goal,
        relative=relative,
        maximum=maximum,
        initial=initial,
        next_value=current + direction,
        owner=owner,
        attribute=attribute,
        button=button,
        box=button,
        id=target,
        target=target,
        satisfied=not direction,
        label=label,
        request=request,
        reason=reason,
        rule=rule,
        rules=plan["rules"],
        site=site,
        source=source,
    )


def propose(plan, request, state, layout):
    """Resolve the confirmed text request. Targets are one-based discrete levels."""
    try:
        return _observe(plan, request, state, layout)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None


def readback(previous, state, layout):
    """Accept only the next unit change at the original site from a newer OCR packet."""
    try:
        if not previous or previous["satisfied"]:
            return None
        return _observe(dict(rules=previous["rules"]), previous["request"], state, layout, previous)
    except (ValueError, TypeError, KeyError, AttributeError, OverflowError):
        return None
