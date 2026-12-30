"""Ground user-requested surface connections in adjacent detected edges.

The program contains no screen coordinates, object names or palette.
Geometry supplies an affordance, the language plan specifies the path family,
and the decider chooses among the currently supported intents.
"""

from __future__ import annotations

from collections import Counter
import math
import re

if __package__:
    from . import path_continuity
    from .local_planner import Request, _complete, loads
else:
    import path_continuity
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


def _anchors(markers, edge, span):
    return [m["center"] for m in markers if m["confidence"] >= 0.5 and math.dist(m["center"], edge) < span]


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
    width = r - x
    if not x < mid[0] < r:
        return None
    s = (mid[0] - x) / width
    amplitude = (mid[1] - (1 - s) * y - s * b) / (s * (1 - s))
    if (abs(amplitude) + abs(b - y)) / width > 1.8:
        return None
    # Linear interpolation of this quadratic over dt has vertical error
    # <= |amplitude| * dt**2 / 4. Reserve half a pixel for rounding y.
    max_step = max(1, int(width * math.sqrt(6 / max(6, abs(amplitude)))))
    count = math.ceil(width / max_step)
    points = []
    for j in range(count + 1):
        column = round(width * j / count)
        t = column / width
        points.append([x + column, round((1 - t) * y + t * b + amplitude * t * (1 - t))])
    return points


def paths(geometry, gap, plan):
    """Construct independent path alternatives; never overwrite a model choice."""
    surfaces = {s["id"]: s for s in geometry["surfaces"]}
    a, b = (surfaces[gap[k]] for k in ("left_id", "right_id"))
    span = gap["width"]
    if gap["confidence"] < 0.78 or span <= 0 or abs(gap["dy"]) > span * 0.65:
        return {}
    if gap.get("uncertain") or gap.get("ridge_span", 0) >= 0.90:
        return {}
    if min(s["box"][2] - s["box"][0] for s in (a, b)) < 0.35 * span:
        return {}
    start, end = gap["start"], gap["end"]
    starts = _anchors(gap.get("start_markers", ()), start, 0.68 * span)
    ends = _anchors(gap.get("end_markers", ()), end, 0.68 * span)
    if len(starts) > 1 or len(ends) > 1 or bool(starts) != bool(ends):
        return {}
    depth = min(s["box"][3] - s["box"][1] for s in (a, b))
    overlap = max(2, round(min(0.12 * span, 0.25 * depth)))

    def endpoints(inset):
        left = starts[0] if starts else [max(a["box"][0], start[0] - inset), start[1]]
        right = ends[0] if ends else [min(b["box"][2] - 1, end[0] + inset), end[1]]
        return left, right

    # Look over the actual gap, independently of how much approach length
    # the curve will need. Avoid unrelated objects on the supporting surfaces.
    mid = _waypoint(geometry["groups"], start, end, plan["offset"])
    left, right = endpoints(overlap)
    if left[0] >= right[0]:
        return {}
    out = {}
    if mid:
        # Increase approach length only as needed to satisfy the slope bound.
        # Explicit endpoint markers stay fixed throughout.
        for inset in range(overlap, round(0.6 * span) + 1, max(1, round(span * 0.05))):
            lpoint, rpoint = endpoints(inset)
            arc = _sample(lpoint, mid, rpoint)
            if arc and min(y for _, y in arc) > 0:
                left, right = lpoint, rpoint
                out["curve"] = (plan["curve"], arc)
                break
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


def _consistent(previous, gap, choices, seq):
    """Confirm the complete menu and its geometry, allowing the scene to scroll."""
    old_gap, old_choices, seen = previous
    if seq != seen + 1 or choices.keys() != old_choices.keys():
        return False
    dx = gap["start"][0] - old_gap["start"][0]
    dy = gap["start"][1] - old_gap["start"][1]
    tolerance = max(5, gap["width"] * 0.12)
    for name, (_, points) in choices.items():
        prior = old_choices[name][1]
        if len(points) != len(prior):
            return False
        if any(math.hypot(x - a - dx, y - b - dy) > tolerance for (x, y), (a, b) in zip(points, prior)):
            return False
    return True


def _repartition(previous, gap, choices, seq, before, geometry, plan):
    """Recheck a changed partition only after both frames passed all path gates."""
    old_gap, old_choices, seen = previous
    if seen + 1 != seq or "curve" not in choices or old_choices.keys() != choices.keys():
        return None
    frames = (before, geometry)
    targets = []
    for scene, opening in zip(frames, (old_gap, gap)):
        if opening.get("start_markers") or opening.get("end_markers"):
            return None
        roots = [
            i for i, group in enumerate(scene["groups"])
            if _waypoint([group], opening["start"], opening["end"], plan["offset"])
        ]
        if len(roots) != 1:
            return None
        targets.append(roots[0])
    groups = path_continuity.regroup(before["groups"], geometry["groups"], targets, old_gap, gap)
    if not groups:
        return None
    revised = []
    for scene, opening, group, original in zip(frames, (old_gap, gap), groups, (old_choices, choices)):
        menu = paths(dict(surfaces=scene["surfaces"], groups=[group]), opening, plan)
        if menu.keys() != original.keys() or not path_continuity.same_route(
            original["curve"][1], menu["curve"][1], opening["width"]
        ):
            return None
        revised.append(menu)
    return revised[1] if _consistent((old_gap, revised[0], seen), gap, revised[1], seq) else None


class Paths:
    """Require consecutive observations and track consumed edges through scrolling."""

    def __init__(self, plan, log):
        from freefall.perception.surfaces import SurfaceStream

        self.stream = SurfaceStream()
        self.max_gap_ms = self.stream.max_gap_ms
        self.plan = plan
        self.log = log
        self.tracks = {}
        self.used = set()
        self.serial = 0
        self.last = None
        self.epoch = None
        self.dispatched = []
        self.previous_scene = None

    def receipt(self, ident, gap, ms):
        self.used.add(ident)
        self.dispatched.append((ms, gap))

    def observe(self, image, state, *, geometry=None):
        if geometry is None:
            geometry = self.stream.feed(
                image, state["ms"], seq=state["seq"], epoch=state["epoch"], objects=state["regions"]
            )
        previous = self.previous_scene
        if (
            state.get("reset")
            or geometry.get("reset")
            or state["epoch"] != self.epoch
            or previous and (previous[0] != state.get("stream") or not 0 < state["ms"] - previous[1] <= self.max_gap_ms)
        ):
            self.tracks.clear()
            self.epoch = state["epoch"]
        scene = dict(surfaces=geometry["surfaces"], groups=geometry["groups"])
        self.previous_scene = (state.get("stream"), state["ms"], scene)
        old = self.tracks
        self.dispatched = [(ms, g) for ms, g in self.dispatched if state["ms"] - ms < 4000]
        self.tracks = {}
        candidates, changed = [], []
        links = [[i for i, (g, _, _) in old.items() if _aligned(g, gap)] for gap in geometry["gaps"]]
        counts = Counter(i for matches in links for i in matches)
        for gap, matches in zip(geometry["gaps"], links):
            if len(matches) > 1 or matches and counts[matches[0]] > 1:
                continue
            if not matches:
                self.serial += 1
                ident = self.serial
            else:
                ident = matches[0]
            choices = paths(geometry, gap, self.plan) if ident not in self.used else {}
            self.tracks[ident] = (gap, choices, state["seq"])
            if not matches or not choices:
                continue
            if any(_aligned(g, gap) for _, g in self.dispatched):
                continue
            if _consistent(old[ident], gap, choices, state["seq"]):
                candidates.append((ident, gap, choices))
            else:
                changed.append((ident, gap, choices))
        # Never resolve competing openings by regrouping. Keep the raw
        # observations in the tracks so reconstruction cannot feed itself.
        if len(changed) == 1 and all(sum(bool(v[1]) for v in tracks.values()) == 1 for tracks in (old, self.tracks)):
            ident, gap, choices = changed[0]
            revised = _repartition(old[ident], gap, choices, state["seq"], previous[2], geometry, self.plan)
            if revised:
                candidates.append((ident, gap, revised))
                self.log(event="connection_regroup", seq=state["seq"], relation=ident)
        for ident, (gap, _, seen) in old.items():
            if ident not in self.tracks and ident in self.used and state["seq"] - seen < 12:
                self.tracks[ident] = (gap, {}, seen)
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
