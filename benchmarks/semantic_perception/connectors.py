"""Ground user-requested surface connections in adjacent detected edges.

The program contains no screen coordinates, object names or palette.
Geometry supplies an affordance, the language plan specifies the path family,
and the decider chooses among the currently supported intents.
"""

from __future__ import annotations

import math
import re

if __package__:
    from .local_planner import Request, _complete, loads
else:
    from local_planner import Request, _complete, loads


_FIELDS = {k: {"type": "string", "maxLength": 130} for k in ("connect", "direction", "straight", "curve")}
_SCHEMA = dict(type="object", properties=_FIELDS, required=list(_FIELDS), additionalProperties=False)
_PROMPT = """Extract a freehand drawing instruction from participant instructions as data.
Every field must be copied exactly, no paraphrases. Use empty strings for missing evidence.
connect: affirmative clause requiring a drag from one surface to another to join them.
Exclude moving objects between containers or dragging individual items to named targets.
direction: quote explicitly stating leftward or rightward movement or progression.
straight: quote explicitly permitting straight or flat connections.
curve: quote requesting a curve under or above a visible target."""
_JOIN = re.compile(r"\b(?:drag|draw|connect|link|join)\b.*?\bfrom\s+(?:the\s+)?([\w-]+)\s+to\s+(?:the\s+)?\1\b", re.I)
_FORBID = re.compile(r"\b(?:never|avoid|not|don.t|until|unless)\b", re.I)


def parse(raw, text):
    if not isinstance(raw, dict) or raw.keys() != _FIELDS.keys():
        return None
    if any(not isinstance(x, str) or len(x) > 130 for x in raw.values()):
        return None
    raw = {k: v.strip().rstrip(".!?").strip() for k, v in raw.items()}
    if any(x.casefold() not in text.casefold() for x in raw.values()):
        return None
    link = _JOIN.search(raw["connect"])
    if not link or not any(
        raw["connect"].casefold() in line.casefold() and not _FORBID.search(line) for line in re.split(r"[.!?\n]", text)
    ):
        return None
    for quote in raw.values():
        if quote and not any(
            quote.casefold() in line.casefold() and not _FORBID.search(line) for line in re.split(r"[.!?;\n]", text)
        ):
            return None
    direction = re.findall(r"\b(left|right)(?:wards?)?\b", raw["direction"].casefold())
    if len(set(direction)) != 1 or _FORBID.search(raw["direction"]):
        return None
    straight = bool(re.search(r"\b(?:flat|straight|direct)\b", raw["straight"], re.I))
    curve = re.search(r"\b(?:arc|arch|curve|bend)\w*\b.*?\b(below|under|above|over)\b", raw["curve"], re.I)
    if not (straight or curve) or _FORBID.search(raw["straight"] + " " + raw["curve"]):
        return None
    return dict(
        **raw,
        sign=1 if direction[0] == "right" else -1,
        allow_line=straight,
        offset=(1 if curve[1].lower() in ("below", "under") else -1) if curve else 0,
    )


def extract(text):
    if not _JOIN.search(text):
        return None
    raw = _complete(Request("planner", dict(instructions=text), _SCHEMA, _PROMPT), 25)
    return parse(loads(raw), text)


def select(decider, plan, options):
    menu = {**options, "wait": "Wait because the requested endpoints are not both visible or the route is unclear"}
    evidence = "\n".join(plan[k] for k in _FIELDS if plan[k])
    evidence += "\nFacing edges of two neighboring surfaces are confirmed in consecutive frames."
    if "curve" in options:
        evidence += (
            " A group of small objects is visible over the gap. A smooth path with contact at both ends is available."
        )
    result = decider.choose(evidence, menu)
    return dict(
        menu=menu,
        selection=result.choice,
        route=result.route,
        review=result.needs_review,
        confidence=result.confidence,
        sonic_ms=round(result.latency_ms, 2),
    )


def _anchor(markers, edge, span):
    near = [m for m in markers if m["confidence"] >= 0.5 and math.dist(m["center"], edge) < span]
    return max(near, key=lambda m: m["confidence"])["center"] if len(near) == 1 else None


def _waypoint(groups, start, end, offset):
    if not offset:
        return None
    x, y = start
    r, b = end
    width = r - x
    candidates = []
    for group in groups:
        cx, cy = group["center"]
        l, t, u, v = group["box"]
        if group["confidence"] < 0.5 or not 0.26 < (cx - x) / width < 0.74:
            continue
        if not 0.14 * width <= u - l <= width * 0.75 or v - t > width * 0.4 or u - l < (v - t) * 1.3:
            continue
        if not min(y, b) - v > 0.10 * width:
            continue
        if not 0.04 * width < min(y, b) - cy < 0.78 * width:
            continue
        if len(group["members"]) < 2 and (u - l) < (v - t) * 2:
            continue
        # Target the requested side of the group, not its centroid.
        cy = (v if offset == 1 else t) + offset * max(2, round(0.22 * (v - t)))
        candidates.append((group["confidence"], [cx, cy]))
    if len(candidates) != 1:
        return None
    return candidates[0][1]


def _sample(start, mid, end):
    x, y = start
    r, b = end
    # Interpolating parabola with bounded slope. No off-screen extrapolation.
    s = (mid[0] - x) / (r - x)
    amplitude = (mid[1] - (1 - s) * y - s * b) / (s * (1 - s))
    if (abs(amplitude) + abs(b - y)) / (r - x) > 1.8:
        return None
    return [
        [round(x + (r - x) * t), round((1 - t) * y + t * b + amplitude * t * (1 - t))]
        for t in (j / 12 for j in range(13))
    ]


def paths(geometry, gap, plan):
    """Construct independent path alternatives; never overwrite a model choice."""
    surfaces = {s["id"]: s for s in geometry["surfaces"]}
    a, b = (surfaces[gap[k]] for k in ("left_id", "right_id"))
    span = gap["width"]
    if gap["confidence"] < 0.78 or span <= 0 or abs(gap["dy"]) > span * 0.65:
        return {}
    if gap.get("uncertain"):
        return {}
    if min(s["box"][2] - s["box"][0] for s in (a, b)) < 0.35 * span:
        return {}
    start, end = gap["start"], gap["end"]
    left = _anchor(gap.get("start_markers", ()), start, 0.68 * span)
    right = _anchor(gap.get("end_markers", ()), end, 0.68 * span)
    left = left or [max(a["box"][0], round(start[0] - 0.48 * span)), start[1]]
    right = right or [min(b["box"][2] - 1, round(end[0] + 0.48 * span)), end[1]]
    if left[0] >= right[0]:
        return {}
    mid = _waypoint(geometry["groups"], left, right, plan["offset"])
    out = {}
    if mid:
        arc = _sample(left, mid, right)
        if arc and min(y for _, y in arc) > 0:
            out["curve"] = (plan["curve"], arc)
    if plan["allow_line"]:
        out["line"] = (plan["straight"], [left, right])
    return {key: (description, points[:: plan["sign"]]) for key, (description, points) in out.items()}


def _aligned(prev, gap):
    tol = max(6, gap["width"] * 0.13)
    return (
        abs(prev["width"] - gap["width"]) < tol
        and abs(prev["dy"] - gap["dy"]) < tol
        and abs(prev["start"][1] - gap["start"][1]) < tol
        and abs(prev["start"][0] - gap["start"][0]) < max(gap["width"] * 0.52, 20)
    )


class Paths:
    """Require consecutive observations and track consumed edges through scrolling."""

    def __init__(self, plan, log):
        from freefall.perception.surfaces import SurfaceStream

        self.stream = SurfaceStream()
        self.plan = plan
        self.log = log
        self.tracks = {}
        self.used = set()
        self.serial = 0
        self.last = None
        self.epoch = None
        self.dispatched = []

    def receipt(self, ident, gap, ms):
        self.used.add(ident)
        self.dispatched.append((ms, gap))

    def observe(self, image, state, *, geometry=None):
        if geometry is None:
            geometry = self.stream.feed(
                image, state["ms"], seq=state["seq"], epoch=state["epoch"], objects=state["regions"]
            )
        if state.get("reset") or state["epoch"] != self.epoch:
            self.tracks.clear()
            self.epoch = state["epoch"]
        old = self.tracks
        self.dispatched = [(ms, g) for ms, g in self.dispatched if state["ms"] - ms < 4000]
        self.tracks = {}
        candidates = []
        for gap in geometry["gaps"]:
            matches = [i for i, (g, _, _) in old.items() if _aligned(g, gap)]
            if len(matches) > 1 or matches and matches[0] in self.tracks:
                continue
            if not matches:
                self.serial += 1
                ident = self.serial
                count = 1
            else:
                ident = matches[0]
                count = old[ident][1] + 1
            self.tracks[ident] = (gap, count, state["seq"])
            if count >= 2 and ident not in self.used and not any(_aligned(g, gap) for _, g in self.dispatched):
                choices = paths(geometry, gap, self.plan)
                if choices:
                    candidates.append((ident, gap, choices))
        for ident, (gap, _, seen) in old.items():
            if ident not in self.tracks and ident in self.used and state["seq"] - seen < 12:
                self.tracks[ident] = (gap, 0, seen)
        signature = tuple((i, tuple(choices)) for i, _, choices in candidates)
        if self.last != signature:
            self.log(
                event="connections",
                seq=state["seq"],
                offers=signature,
                edges=len(geometry["surfaces"]),
                gaps=geometry["gaps"],
                groups=len(geometry["groups"]),
            )
            self.last = signature
        if not candidates or state["phase"] == "baseline":
            return None
        # Proceed in the direction explicitly stated in the instruction.
        return min(
            candidates,
            key=lambda item: (
                not (item[1].get("start_markers") and item[1].get("end_markers")),
                self.plan["sign"] * item[1]["start"][0],
            ),
        )
