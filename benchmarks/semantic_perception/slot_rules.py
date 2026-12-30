"""Translate explicit placement instructions and grounded records into finite constraints.

This module neither resolves names nor invents missing observations. Members are
zero-based indices in the observed group. Times follow the bound visual axis,
including across midnight. A solution is a placement, never a UI action.
"""

from __future__ import annotations

import re
from unicodedata import normalize

from freefall.perception import allocation

NODE_LIMIT = 20_000
_PLACE = r"\b(?:select|choose|place|put|assign|allocate|move|pick|tap|click|drag|use|fill|schedule)\b"
_SLOT = r"\b(?:slots?|cells?|positions?|spaces?|spots?)\b"
_CROSSED = r"\b(?:crossed(?: out| off)?|struck(?: through| out)|strike ?through|slashed)\b"
_CLOSED = r"\b(?:closed|blocked|unavailable|reserved)\b"
_DENY = r"\b(?:no|never|not|cannot|avoid|skip|exclude|ignore|without|forbid|forbidden|prohibited)\b"
_LATEST = r"\b(?:latest|last|newest|most recent|updated)\b"
_UPDATE = r"\b(?:changes?|updates?|corrections?|amendments?|newer|revised)\b"
_REPLACE = r"\b(?:overrides?|replaces?|supersedes?|takes? (?:precedence|priority))\b"
_ANY = r"\bany (?:(?:open|empty|available|valid|allowed|free|suitable) )*"
_CONTROL = re.compile(
    r"\b(?:click(?:ing)?|tap(?:ping)?|press(?:ing)?|select(?:ing)?|pick(?:ing)?|choos(?:e|ing)|"
    r"assign(?:ing)?|allocat(?:e|ing)|confirm(?:ation|ing)?)\b"
)
_GATE = re.compile(
    r"\b(?:when|whenever|after|before|until|once(?= )|only|while|pending|requires?|approval|permission|consent)\b"
)
# The executor can prove completed placements, but cannot observe external
# permission, readiness or an arbitrary condition following a check mark.
_COMPLETION = re.compile(
    r"\b(?:then\s+(?:(?:click|tap|select)\s+)?|(?:click|tap|select)\s+)[✓✔]\ufe0f?\s+"
    r"(?:(?:when|once)\s+(?:done|finished|complete|completed)|after\s+(?:finishing|completion))\s*[.!]?\s*$",
    re.I,
)
_FLAGS = (
    "allow_empty",
    "exclude_crossed",
    "latest_wins",
    "respect_closed",
    "before",
    "after",
    "order_by_time",
    "any_tag",
    "any_slot",
)


def completion_authorized(clause):
    return bool(_COMPLETION.search(clause))


def extract(instructions):
    """Recognize a small affirmative English grammar. Do not infer from a UI theme."""
    flags = dict.fromkeys(_FLAGS, False)

    def unknown(reason):
        return dict(status="unknown", reason=reason, **dict.fromkeys(_FLAGS, False))

    if not isinstance(instructions, str) or len(instructions) > 32_768:
        return unknown("invalid_instructions")
    text = normalize("NFKC", instructions).casefold()
    text = re.sub(r"n['’]t\b", " not", text)
    # Keep qualifiers attached. Split coordinated commands only at an
    # independent instruction, so a closure cannot mask a placement prohibition.
    for part in re.split(r"[.!;\n]|(?<=\?)|\band\s+(?=(?:leave|keep|avoid|skip|exclude|never|do not)\b)", text):
        body = _COMPLETION.sub("", part)
        if re.search(r"[✓✔]", body):
            return unknown("unclear_confirmation")
        line = " ".join(re.findall(r"[a-z0-9]+", body))
        if not line:
            continue
        deny = re.search(_DENY, line)
        conditional = re.search(r"\b(?:if|unless|except|but|instead|otherwise|provided|depending)\b", line)
        command = re.search(_PLACE + r"(?: \w+){0,7} " + _SLOT, line)
        crossed = re.search(_CROSSED, line)
        closed = re.search(_CLOSED, line)
        # The first operation selects a member. Its prohibition can appear
        # separately from the grant to choose a location.
        control = _CONTROL.search(line) or body != part
        if re.search(r"\b(?:wait|ask|obtain|seek|request|require|need)\b.*\b(?:approval|permission|consent)\b", line):
            return unknown("unclear_permission")
        if (command or control) and ("?" in body or _GATE.search(line) or conditional or (deny and control)):
            return unknown("unclear_permission")
        if crossed or closed:
            if conditional or re.search(
                r"\b(?:never|not) (?:avoid|exclude|skip|ignore|leave|keep|forbidden|excluded|prohibited|unavailable)\b",
                line,
            ):
                return unknown("unclear_exclusion")
            if crossed:
                if not (deny or re.search(r"\b(?:forbidden|excluded|invalid|disallowed|unavailable)\b", line)):
                    return unknown("unclear_mark")
                flags["exclude_crossed"] = True
            if closed:
                empty = re.search(r"\b(?:leave|keep|remain|stay|be)\b.*\b(?:empty|clear|vacant|unused)\b", line)
                if not (empty or deny):
                    return unknown("unclear_closure")
                flags["respect_closed"] = True
        if command and not (closed or crossed):
            if (
                deny
                or conditional
                or not re.fullmatch(r"(?:please )?(?:you (?:can|may|must|should) )?", line[: command.start()])
                or re.search(r"\b(?:that|which|where|whose|matching|marked)\b", line[command.end() :])
            ):
                return unknown("unclear_permission")
            flags["allow_empty"] = True
            flags["any_slot"] |= bool(re.search(_ANY + _SLOT, command.group()))
            # The label after the preposition is supplied by the instructions.
            # A time qualifier or unrelated later command is not a free label.
            tail = line[command.end() :]
            axis = re.match(r" (?:on|in|under|at|within|from|across) " + _ANY + r"([a-z]+)\b", tail)
            if axis and not re.fullmatch(r"times?|dates?|days?|hours?|minutes?|moments?", axis[1]):
                flags["any_tag"] = True

        latest = (
            re.search(_LATEST, line)
            and re.search(
                r"\b(?:requests?|instructions?|updates?|changes?|rules?|corrections?|versions?|preferences?)\b", line
            )
            and re.search(r"\b(?:use|follow|honou?r|apply|prefer|accept|keep|wins?|prevails?)\b", line)
        )
        action = re.search(_REPLACE, line)
        replacing = action and (
            re.search(_UPDATE, line[: action.start()]) or re.search(_LATEST, line[: action.start()])
        )
        if action and not replacing and (re.search(_UPDATE, line) or re.search(_LATEST, line)):
            return unknown("contradictory_update")
        if latest or replacing:
            if conditional or deny:
                return unknown("unclear_update")
            flags["latest_wins"] = True
        if re.search(r"\bignore\b.*" + _LATEST, line):
            return unknown("contradictory_update")

        ordered = re.search(
            r"\b(?:sort|arrange|order|ordered|sequence|compare|place)\b.*\b(?:chronologically|by time|time order)\b"
            r"|\bchronological order\b",
            line,
        )
        for op, expected in (("before", "earlier"), ("after", "later")):
            definition = re.search(rf"\b{op} (?:means?|indicates?|denotes?|is|refers to)\b.*?\b(earlier|later)\b", line)
            if definition:
                if definition[1] != expected:
                    return unknown("conflicting_time_order")
                ordered = True
        if ordered:
            if deny or conditional or re.search(r"\b(?:reverse|descending)\b", line):
                return unknown("unclear_order")
            # Earlier and later are inverse strict comparisons on one clock axis.
            flags.update(before=True, after=True, order_by_time=True)
    if not flags["allow_empty"]:
        return unknown("no_placement_permission")
    return dict(status="observed", reason="placement_instruction", **flags)


def _require(condition, reason):
    if not condition:
        raise ValueError(reason)


def _index(value, size):
    return type(value) is int and 0 <= value < size


def _grid(axes, grid):
    _require(isinstance(grid, dict) and isinstance(axes, dict), "invalid_geometry")
    _require(grid.get("status") == axes.get("status") == grid.get("member_status") == "observed", "unobserved")
    size = grid.get("shape")
    _require(
        isinstance(size, (tuple, list))
        and len(size) == 2
        and all(type(n) is int and n >= 1 for n in size)
        and size[0] * size[1] <= allocation.MAX_CELLS,
        "invalid_shape",
    )
    members = grid.get("members")
    _require(isinstance(members, list) and 0 < len(members) <= allocation.MAX_ITEMS, "invalid_members")
    axis, tag_axis = axes.get("time_axis"), axes.get("tag_axis")
    _require((axis, tag_axis) in (("row", "col"), ("col", "row")), "invalid_axes")
    n, m = size if axis == "row" else size[::-1]
    labels, tags = axes.get("times"), axes.get("tag_boxes")
    _require(isinstance(labels, list) and len(labels) == n and isinstance(tags, list) and len(tags) == m, "labels")
    _require(all(isinstance(t, str) and re.fullmatch(r"(?:[01]\d|2[0-3]):[0-5]\d", t) for t in labels), "clock")
    minutes = [int(t[:2]) * 60 + int(t[3:]) for t in labels]
    if n > 1:
        step = (minutes[1] - minutes[0]) % 1440
        _require(
            0 < step * (n - 1) < 1440
            and axes.get("step_minutes", step) == step
            and all((b - a) % 1440 == step for a, b in zip(minutes, minutes[1:])),
            "clock_spacing",
        )
    cells = grid.get("cells")
    _require(isinstance(cells, list) and len(cells) == n * m, "incomplete_grid")
    positions, blocked = set(), set()
    for cell in cells:
        _require(isinstance(cell, dict), "invalid_cell")
        r, c = cell.get("row"), cell.get("col")
        _require(_index(r, size[0]) and _index(c, size[1]) and (r, c) not in positions, "invalid_cell")
        positions.add((r, c))
        _require(cell.get("occupancy") in ("empty", "occupied"), "unclear_occupancy")
        if cell["occupancy"] == "occupied":
            blocked.add((r, c))
    return range(len(members)), sorted(positions), blocked


def _compile(plan, axes, records, items, blocked):
    _require(isinstance(records, list) and len(records) <= allocation.MAX_RELATIONS, "invalid_records")
    axis, other = axes["time_axis"], axes["tag_axis"]
    times, tags = axes["times"], len(axes["tag_boxes"])
    allowed, forbidden, links = {}, {}, {}
    conflict = False
    for row in records:
        _require(isinstance(row, dict) and {"uid", "kind"} <= row.keys(), "invalid_record")
        uid, kind = row["uid"], row["kind"]
        fields = row.keys() - {"uid", "kind"}
        _require(fields and fields <= {"tag", "time", "excluded_times", "relation"}, "unknown_field")
        values = {}
        if "time" in row:
            _require(row["time"] in times, "unknown_time")
            values[axis] = [times.index(row["time"])]
        if "tag" in row:
            _require(_index(row["tag"], tags), "unknown_tag")
            values[other] = [row["tag"]]
        if kind == "closed":
            _require(plan["respect_closed"] and uid is None and fields == {"time", "tag"}, "invalid_closure")
            blocked.add((values["row"][0], values["col"][0]))
            continue
        _require(kind in ("request", "change") and _index(uid, len(items)), "unknown_member")
        change = kind == "change"
        _require(not change or plan["latest_wins"] and uid in allowed, "unsupported_change")
        current = allowed.setdefault(uid, {})
        for field, value in values.items():
            if not change and field in current and current[field] != value:
                conflict = True
            current[field] = value
        if "excluded_times" in row:
            denied = row["excluded_times"]
            _require(
                isinstance(denied, list) and len(denied) <= len(times) and all(t in times for t in denied),
                "invalid_exclusion",
            )
            _require(denied or len(fields) > 1, "empty_request")
            if denied:
                _require(plan["exclude_crossed"], "unsupported_exclusion")
                excluded = forbidden.setdefault(uid, {}).setdefault(axis, set())
                if change:
                    excluded.clear()
                excluded.update(times.index(t) for t in denied)
        if "relation" in row:
            link = row["relation"]
            _require(isinstance(link, dict) and link.keys() <= {"op", "other", "steps"}, "invalid_relation")
            op, target, steps = link.get("op"), link.get("other"), link.get("steps")
            _require(op in ("before", "after") and plan["order_by_time"] and plan[op], "unsupported_relation")
            _require(_index(target, len(items)) and uid != target, "unknown_reference")
            _require(steps is None or type(steps) is int and steps > 0, "invalid_steps")
            relation = (
                (uid, op, target, axis)
                if steps is None
                else (uid, "offset", target, axis, steps if op == "before" else -steps)
            )
            if change:
                links[uid] = []
            links.setdefault(uid, []).append(relation)
    _require(len(allowed) == len(items), "incomplete_members")
    relations = [link for group in links.values() for link in group]
    return dict(allowed=allowed, forbidden=forbidden, blocked=blocked, relations=relations), conflict


def _result(status, reason, assignment=None, nodes=0):
    return dict(status=status, assignment=assignment, reason=reason, nodes=nodes)


def _choose(plan, axis, items, cells, rules):
    result = allocation.solve(items, cells, **rules, max_nodes=NODE_LIMIT)
    status, nodes = result["status"], result["nodes"]
    if status != "ambiguous":
        return _result(status, result["stop"] or status, result["assignment"], nodes)
    witness, second = result["solutions"]
    if plan["any_slot"]:
        return _result("feasible", "free_slot", witness, nodes)
    if not plan["any_tag"]:
        return _result("ambiguous", "multiple_placements", nodes=nodes)
    # Two witnesses can agree on the clock while a third differs. For each
    # non-fixed member, disallow its candidate time and search for a counterexample.
    dimension = 0 if axis == "row" else 1
    for uid in items:
        if axis in rules["allowed"][uid]:
            continue
        chosen = witness[uid][dimension]
        if second[uid][dimension] != chosen:
            return _result("ambiguous", "multiple_times", nodes=nodes)
        denied = rules["forbidden"]
        times = denied.get(uid, {}).get(axis, set()) | {chosen}
        alternate = dict(rules, forbidden={**denied, uid: {axis: times}})
        check = allocation.solve(items, cells, **alternate, max_nodes=NODE_LIMIT - nodes)
        nodes += check["nodes"]
        if check["solutions"]:
            return _result("ambiguous", "multiple_times", nodes=nodes)
        if check["status"] != "inconsistent":
            return _result("timeout", "time_proof_incomplete", nodes=nodes)
    return _result("feasible", "free_tag_fixed_times", witness, nodes)


def resolve(plan, axes, grid, records):
    """Return {status, assignment, reason, nodes}. Only unique/feasible carry placements.

    Only an explicit change can replace a previous property. Other properties
    persist. Positive time, excluded times, tag and relation are distinct fields.
    A closure must identify a complete cell. All records must belong to this grid.
    """
    try:
        _require(
            isinstance(plan, dict)
            and plan.get("status") == "observed"
            and plan.get("allow_empty")
            and all(type(plan.get(k)) is bool for k in _FLAGS),
            "no_placement_permission",
        )
        items, cells, blocked = _grid(axes, grid)
        rules, conflict = _compile(plan, axes, records, items, blocked)
        if conflict:
            return _result("inconsistent", "conflicting_requests")
        return _choose(plan, axes["time_axis"], items, cells, rules)
    except ValueError as exc:
        return _result("unknown", str(exc))


def forced(plan, axes, grid, records):
    """Return only cells shared by every legal completion of an ambiguous grid.

    This is a partial proof. No free choice is committed, and no member is
    removed before checking another. All searches share one node budget.
    """
    decision = resolve(plan, axes, grid, records)
    if decision["status"] != "ambiguous":
        return {}
    items, cells, blocked = _grid(axes, grid)
    rules, conflict = _compile(plan, axes, records, items, blocked)
    if conflict:
        return {}
    remaining = NODE_LIMIT - decision["nodes"]
    result = allocation.solve(items, cells, **rules, max_nodes=remaining)
    if result["status"] != "ambiguous":
        return {}
    if result["exhaustive"]:
        return result["forced"]
    remaining -= result["nodes"]
    witness, other = result["solutions"]
    denied = rules["forbidden"]
    proven = {}
    for uid, cell in witness.items():
        if other[uid] != cell:
            continue
        # Excluding the exact cell tests a change of either axis. Preserve
        # earlier exclusions and all constraints on the other members.
        limits = denied.get(uid, {})
        different = {**limits, "cell": set(limits.get("cell", ())) | {cell}}
        alternate = dict(rules, forbidden={**denied, uid: different})
        check = allocation.solve(items, cells, **alternate, max_nodes=remaining)
        remaining -= check["nodes"]
        if check["status"] == "timeout":
            return {}
        if check["exhaustive"] and check["status"] == "inconsistent":
            proven[uid] = cell
    return proven
