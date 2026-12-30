"""Aim by an explicit relative drag in a named, directly observed view.

This action only positions the pointer-controlled reticle. Aiming never
implies permission to issue any other command, including a keyboard press.
"""

from __future__ import annotations

import math
import re
import cv2 as cv

_NEG = re.compile(r"\b(?:not|no|never|don't|don’t|avoid|wait|after|before|unless|without|if|until)\b", re.I)
_AIM = re.compile(
    r"\b(?:aim|point|align|position)\b.*\b(?:just |slightly )?(ahead of|in front of|at|on)\s+(?:the\s+)?(\w+)\b", re.I
)
_MOVE = re.compile(r"\bdrag\s+(?:in|inside|within|on)\s+(?:the\s+)?([\w -]+?)\s+(view|panel|window|viewport)\b", re.I)


def extract(text):
    lines = [s.strip() for s in re.split(r"[.!?\n;]", text) if not _NEG.search(s)]
    moves = [(s, m) for s in lines if (m := _MOVE.search(s))]
    aims = [(s, m) for s in lines if (m := _AIM.search(s))]
    if len(moves) != 1 or len(aims) != 1 or not re.search(r"\b(?:crosshair|reticle|aiming mark)\b", text, re.I):
        return None
    move, drag = moves[0]
    aim, focus = aims[0]
    names = [n.strip() + " " + drag[2] for n in re.split(r"\bor\b", drag[1], flags=re.I) if n.strip()]
    return dict(drag=move, aim=aim, views=names, lead=focus[1].lower() not in ("at", "on"))


def decide(decider, plan):
    menu = {
        "align": "Drag the aiming mark to the measured target position in the requested view.",
        "wait": "Wait for a unique aiming mark and a consistent target trajectory.",
    }
    evidence = (
        plan["drag"]
        + " "
        + plan["aim"]
        + "\nOnly apply if a single moving target and the aiming mark are observed together in a permitted view."
    )
    response = decider.choose(evidence, menu)
    return dict(
        menu=menu,
        selection=response.choice,
        review=response.needs_review,
        confidence=response.confidence,
        route=response.route,
        sonic_ms=round(response.latency_ms, 2),
    )


def _words(line):
    return " ".join(re.findall(r"\w+", line.casefold()))


def select_view(layout, plan):
    if layout["ambiguous"]:
        return None
    names = {_words(n) for n in plan["views"]}
    candidates = []
    for v in layout["views"]:
        labels = {_words(t["text"]) for t in v["labels"] if t.get("text")}
        if v.get("title"):
            labels.add(_words(v["title"]))
        if any(label == name or label.startswith(name + " ") for label in labels for name in names):
            candidates.append(v)
    return candidates[0] if len(candidates) == 1 else None


def reread(image, labels, plan, engine):
    """Ask the same local reader about small title badges before giving up."""
    from freefall.perception.viewports import analyze_views

    objects = [dict(o, id=i, status="observed") for i, o in enumerate(labels)]
    layout = analyze_views(image, dict(objects=objects))
    if layout["ambiguous"] or select_view(layout, plan):
        return labels
    patches = []
    for view in layout["views"]:
        for x, y, r, b in view["badges"]:
            if r - x < 2 * (b - y) or b - y < 8:
                continue
            inset = max(1, (b - y) // 10)
            box = [x + inset, y + inset, r - inset, b - inset]
            l, t, u, v = box
            crop = cv.resize(image[t:v, l:u], None, fx=2, fy=2, interpolation=cv.INTER_CUBIC)
            patches.append((box, crop))
    if not patches:
        return labels
    small = patches[:8]
    for (box, _), (value, score) in zip(small, engine.recognize([crop for _, crop in small])):
        if score >= 0.85 and any((_words(value) + " ").startswith(_words(name) + " ") for name in plan["views"]):
            labels.append(dict(text=value, box=box, confidence=score))
    return labels


def _inside(rect, point):
    return rect[0] <= point[0] < rect[2] and rect[1] <= point[1] < rect[3]


def displacement(view, anchors, tracks, lead, age_ms):
    inside = [r for r in anchors if _inside(view["box"], r["center"]) and r["confidence"] >= 0.65]
    if len(inside) != 1 or len(tracks) != 1 or not 0 <= age_ms <= 150:
        return None
    anchor = inside[0]
    item = tracks[0]
    if item["confidence"] < 0.65 or item["samples"] < 3 or not _inside(view["box"], item["center"]):
        return None
    x, y, r, b = item["box"]
    diameter = math.sqrt((r - x) * (b - y))
    speed = math.hypot(*item["velocity"])
    if diameter < 2 or speed <= 0 or age_ms * 0.001 * speed > diameter:
        return None
    # Bound any lead by the observed footprint, not a fixed screen distance.
    dt = age_ms / 1000 + (0.5 * diameter / speed if lead else 0)
    target = [round(c + dt * v) for c, v in zip(item["center"], item["velocity"])]
    origin = list(map(round, anchor["center"]))
    if not _inside(view["box"], target) or math.dist(origin, target) < diameter * 0.5:
        return None
    if _inside(anchor["box"], item["center"]):
        return None
    return dict(points=[origin, target], area=list(item["box"]), id=item["id"], confidence=item["confidence"])


class Alignment:
    def __init__(self, plan, choice, log):
        from freefall.perception.local_motion import LocalMotion

        self.plan = plan
        self.enabled = choice["selection"] == "align" and not choice["review"]
        self.log = log
        self.motion = LocalMotion(max_gap_ms=250)
        self.sent = set()
        self.last = None
        self.prior = None

    def receipt(self, offer):
        self.sent.add(offer["token"])
        self.prior = offer

    def ready(self, offer):
        """Require a visible response. A change of track ID alone is not a new request."""
        old = self.prior
        if not old:
            return True
        if old["token"][0] != offer["token"][0] or old["view"] != offer["view"]:
            return False
        dt = (offer["ms"] - old["ms"]) / 1000
        if dt <= 0:
            return False
        start, end = old["points"]
        origin, target = offer["points"]
        dx, dy = end[0] - start[0], end[1] - start[1]
        length = math.hypot(dx, dy)
        along = (origin[0] - start[0]) * dx + (origin[1] - start[1]) * dy
        if length <= 0 or along < max(2, length * 0.08) * length:
            return False
        x, y, r, b = old["area"]
        size = math.hypot(r - x, b - y)
        prediction = [z + dt * v for z, v in zip(end, old["velocity"])]
        # An unrelated motion can briefly become the only visible track.
        # The prediction only vetoes an inconsistent offer; it never supplies a point.
        return dt > 1.5 or math.dist(prediction, target) < size

    def observe(self, image, state, clock):
        from freefall.perception.viewports import analyze_views
        from freefall.perception.reticles import detect

        if not self.enabled or state.get("reset") or state["phase"] == "baseline":
            self.prior = None
            return None
        view = select_view(analyze_views(image, state), self.plan)
        signature = tuple(view["box"]) if view else None
        if signature != self.last:
            self.prior = None
            self.log(event="aim_view", seq=state["seq"], box=signature)
            self.last = signature
        if view is None:
            return None
        data = self.motion.feed(image, state["ms"], seq=state["seq"], epoch=state["epoch"], box=view["box"])
        if data["reset"] or len(data["tracks"]) != 1:
            return None
        x, y, r, b = view["box"]
        anchors = detect(image[y:b, x:r])
        anchors = [
            dict(
                row,
                center=[row["center"][0] + x, row["center"][1] + y],
                box=[v + offset for v, offset in zip(row["box"], [x, y, x, y])],
            )
            for row in anchors
        ]
        result = displacement(view, anchors, data["tracks"], self.plan["lead"], clock() - state["ms"])
        if result:
            token = state["epoch"], result["id"]
            if token not in self.sent:
                result.update(token=token, view=signature, ms=state["ms"], velocity=data["tracks"][0]["velocity"])
                if self.ready(result):
                    return result
        return None
