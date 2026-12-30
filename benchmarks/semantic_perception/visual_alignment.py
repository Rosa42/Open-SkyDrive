"""Aim by an explicit relative drag in a named, directly observed view.

This action only positions the pointer-controlled reticle. Aiming never
implies permission to issue any other command, including a keyboard press.
"""

from __future__ import annotations

import math
import re
from collections import deque

import cv2 as cv

_NEG = re.compile(r"\b(?:not|no|never|don't|don’t|avoid|wait|after|before|unless|without|if|until)\b", re.I)
_AIM = re.compile(
    r"\b(?:aim|point|align|position)\b.*\b(?:just |slightly )?(ahead of|in front of|at|on)\s+(?:the\s+)?(\w+)\b", re.I
)
_MOVE = re.compile(r"\bdrag\s+(?:in|inside|within|on)\s+(?:the\s+)?([\w -]+?)\s+(view|panel|window|viewport)\b", re.I)
_WAIT = re.compile(r"\b(?:wait|pause|hold (?:on|off)|stand by|stop (?:aiming|dragging))\b", re.I)
_CUE = re.compile(r"""\b(?:on|upon|when|if|hear|hearing)\s+["“‘']([^"”’']{1,80})["”’']""", re.I)
_MULTIPLE = re.compile(r"\b(?:pair|both|two|multiple|several)\b", re.I)
_ORDER = re.compile(r"\b(?:flash\w*|blink\w*|puls\w*|first|last|earliest|latest)\b", re.I)


def _guards(lines):
    """Capture restrictions independently of the positive drag authorization."""
    for line in lines:
        ordered = _ORDER.search(line)
        if not _WAIT.search(line) and not (_MULTIPLE.search(line) and ordered):
            continue
        cues = _CUE.findall(line)
        if len(cues) == 1 and _words(cues[0]):
            yield dict(rule="cue", cue=_words(cues[0]), clause=line)
        elif _MULTIPLE.search(line) and re.search(r"\b(?:when|if|once|whenever)\b", line, re.I):
            yield dict(rule="multiple", ordered=bool(ordered), clause=line)
        else:
            yield dict(rule="unresolved", clause=line)


def extract(text):
    clauses = [s.strip() for s in re.split(r"[.!?\n;]", text)]
    lines = [s for s in clauses if not _NEG.search(s)]
    moves = [(s, m) for s in lines if (m := _MOVE.search(s))]
    aims = [(s, m) for s in lines if (m := _AIM.search(s))]
    if len(moves) != 1 or len(aims) != 1 or not re.search(r"\b(?:crosshair|reticle|aiming mark)\b", text, re.I):
        return None
    move, drag = moves[0]
    aim, focus = aims[0]
    names = [n.strip() + " " + drag[2] for n in re.split(r"\bor\b", drag[1], flags=re.I) if n.strip()]
    plan = dict(drag=move, aim=aim, views=names, lead=focus[1].lower() not in ("at", "on"))
    if guards := list(_guards(clauses)):
        plan["guards"] = guards
    return plan


def decide(decider, plan):
    menu = {
        "align": "Drag the aiming mark to the measured target position in the requested view.",
        "wait": "Wait for a unique aiming mark and a consistent target trajectory.",
    }
    evidence = (
        plan["drag"]
        + " "
        + plan["aim"]
        + "".join("\n" + guard["clause"] for guard in plan.get("guards", ()))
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


def _anchors(view, anchors):
    return [r for r in anchors if _inside(view["box"], r["center"]) and r["confidence"] >= 0.65]


def _displacement(view, anchors, tracks, lead, age_ms):
    inside = _anchors(view, anchors)
    if not 0 <= age_ms <= 150:
        return None, "stale"
    if len(inside) != 1:
        return None, "multiple_anchors" if inside else "no_anchor"
    if len(tracks) != 1:
        return None, "multiple_tracks" if tracks else "no_track"
    anchor = inside[0]
    item = tracks[0]
    if item["confidence"] < 0.65 or item["samples"] < 3 or not _inside(view["box"], item["center"]):
        return None, "weak_track"
    x, y, r, b = item["box"]
    diameter = math.sqrt((r - x) * (b - y))
    speed = math.hypot(*item["velocity"])
    if diameter < 2 or speed <= 0 or age_ms * 0.001 * speed > diameter:
        return None, "unreliable_motion"
    # Bound any lead by the observed footprint, not a fixed screen distance.
    dt = age_ms / 1000 + (0.5 * diameter / speed if lead else 0)
    target = [round(c + dt * v) for c, v in zip(item["center"], item["velocity"])]
    origin = list(map(round, anchor["center"]))
    if not _inside(view["box"], target):
        return None, "outside_view"
    if math.dist(origin, target) < diameter * 0.5 or _inside(anchor["box"], item["center"]):
        return None, "near_target"
    return dict(points=[origin, target], area=list(item["box"]), id=item["id"], confidence=item["confidence"]), None


def displacement(view, anchors, tracks, lead, age_ms):
    return _displacement(view, anchors, tracks, lead, age_ms)[0]


def _response(points, center):
    start, end = points
    dx, dy = end[0] - start[0], end[1] - start[1]
    length = math.hypot(dx, dy)
    mx, my = center[0] - start[0], center[1] - start[1]
    along = (mx * dx + my * dy) / length if length else 0
    cross = (my * dx - mx * dy) / length if length else 0
    minimum = max(2, length * 0.08)
    status = "response" if along >= minimum else "reverse" if along < 0 else "insufficient"
    return dict(delta=[mx, my], along=round(along, 2), cross=round(cross, 2), required=round(minimum, 2), status=status)


def _separate_changes(old, recent, current):
    """Veto evidence only. A separated change need not be another target."""
    first, middle, last = old[0], recent[0], current[0]
    radius = max(2, round(min(first.shape[:2]) / 100))

    def change(a, b):
        return cv.bitwise_not(cv.inRange(cv.absdiff(a, b), (0, 0, 0), (35, 35, 35)))

    # Require continuing local change across both steps, and reject blinks
    # that return to the starting appearance.
    before = cv.dilate(change(first, middle), None, iterations=radius)
    after = cv.dilate(change(middle, last), None, iterations=radius)
    support = cv.bitwise_and(change(first, last), cv.bitwise_and(before, after))
    # Mask the union on the difference, so a lost OCR line or a changing
    # status badge cannot itself create a second moving patch.
    for start, end in old[1] | recent[1] | current[1]:
        cv.rectangle(support, start, end, 0, -1)
    if cv.countNonZero(support) < 4 * radius**2:
        return False
    regions = cv.dilate(support, None, iterations=radius)
    _, _, stats, _ = cv.connectedComponentsWithStats(regions)
    separated = []
    for x, y, w, h, area in stats[1:]:
        if area < 7 * radius**2 or cv.countNonZero(support[y : y + h, x : x + w]) < 2 * radius**2:
            continue
        center = x + w / 2, y + h / 2
        extent = math.hypot(w, h)
        if any(math.dist(center, p) > 1.5 * max(extent, d) for p, d in separated):
            return True
        separated.append((center, extent))
    return False


class _Competition:
    """Inspect each labeled view separately. Never project points across views."""

    def __init__(self):
        self.history = deque(maxlen=2)

    def observe(self, image, state, views, *, reset=False):
        source = state.get("stream"), state["epoch"], image.shape
        if self.history:
            key, seq, ms, _ = self.history[-1]
            if reset or key != source or seq + 1 != state["seq"] or not 0 < state["ms"] - ms <= 250:
                self.history.clear()
        current = {}
        conflict = None
        for view in views:
            if not view.get("title"):
                continue
            box = tuple(view["box"])
            x, y, r, b = box
            scale = min(1, 384 / max(r - x, b - y))
            if min(r - x, b - y) * scale < 12:
                continue
            tile = cv.resize(image[y:b, x:r], None, fx=scale, fy=scale, interpolation=cv.INTER_LINEAR)
            exclude = set()
            labels = [label["box"] for label in view["labels"] if "box" in label]
            for l, t, u, v in [*labels, *view.get("badges", ())]:
                start = int((l - x) * scale), int((t - y) * scale)
                end = math.ceil((u - x) * scale), math.ceil((v - y) * scale)
                exclude.add((start, end))
            identity = box, _words(view["title"])
            current[identity] = tile, exclude
            if not conflict and len(self.history) == 2:
                old, recent = (entry[-1].get(identity) for entry in self.history)
                if old and recent and _separate_changes(old, recent, current[identity]):
                    conflict = box
        self.history.append((source, state["seq"], state["ms"], current))
        return conflict


class Alignment:
    def __init__(self, plan, choice, log):
        from freefall.perception.local_motion import LocalMotion

        self.plan = plan
        self.enabled = choice["selection"] == "align" and not choice["review"]
        self.log = log
        self.motion = LocalMotion(max_gap_ms=250)
        self._competition = _Competition()
        self.sent = set()
        self.last = None
        self.prior = None
        self._pending_feedback = None
        self._rejections = set()
        self._pending_speech = None
        guards = plan.get("guards", ())
        self._cues = [g["cue"] for g in guards if g["rule"] == "cue"]
        self._multiple = next((g for g in guards if g["rule"] == "multiple"), None)
        self._hold = "wait_unverified" if any(g["rule"] == "unresolved" for g in guards) else None

    def receipt(self, offer):
        self.sent.add(offer["token"])
        self.prior = offer
        self._pending_feedback = offer
        self._rejections.clear()

    def _reject(self, state, reason, **details):
        if reason not in self._rejections:
            self._rejections.add(reason)
            self.log(event="aim_reject", seq=state["seq"], epoch=state["epoch"], reason=reason, **details)

    def _speech_guard(self, speech):
        # A later single track, a new epoch or ASR history eviction cannot
        # prove which target satisfied an earlier wait or ordering condition.
        if self._hold:
            return self._hold
        conditional = self._cues or self._multiple
        if speech is None:
            return "speech_unavailable" if conditional or self._pending_speech is not None else None
        finals = [r for r in speech.sentences if r.final]
        latest = max((r.id for r in finals), default=-1)
        gaps = getattr(speech, "discontinuities", 0)
        if conditional and gaps:
            # A gap can hide an entire cue, including the onset. A later
            # quiet endpoint cannot establish that the condition was met.
            self._hold = "speech_interrupted"
            return self._hold
        # A bare onset need not contain any words. Only a later final in
        # that uninterrupted stream can end the temporary listening pause.
        if self._pending_speech is not None:
            before, previous_gaps = self._pending_speech
            if gaps != previous_gaps or (speech.ready and latest <= before):
                self._hold = "speech_interrupted"
                return self._hold
        self._pending_speech = None if speech.ready else (latest, gaps)
        for row in finals:
            words = _words(row.text)
            if (
                words in ("stop", "hold")
                or _WAIT.search(words)
                or any(" " + cue + " " in " " + words + " " for cue in self._cues)
            ):
                self._hold = "wait_unverified"
            elif _ORDER.search(words) and re.search(r"\b(?:watch|pick|select|choose|target|which)\b", words):
                self._hold = "order_unverified"
        if not speech.ready:
            return "speech_pending"
        return self._hold

    def _feedback(self, state, reason=None, center=None):
        """First post-dispatch observation only. Local movement does not imply success."""
        prior, self._pending_feedback = self._pending_feedback, None
        if prior is None:
            return
        elapsed = state["ms"] - prior["ms"]
        if state["epoch"] != prior["token"][0] or prior.get("seq") != state["seq"] - 1 or not 0 < elapsed <= 250:
            reason = "discontinuity"
        metrics = dict(status="unknown", reason=reason) if reason else _response(prior["points"], center)
        self.log(
            event="aim_feedback",
            source_seq=prior.get("seq"),
            seq=state["seq"],
            epoch=state["epoch"],
            view=prior["view"],
            command=prior["points"],
            elapsed_ms=round(elapsed, 2),
            **metrics,
        )

    def ready(self, offer):
        """Require a visible response. A change of track ID alone is not a new request."""
        return self._veto(offer) is None

    def _veto(self, offer):
        old = self.prior
        if not old:
            return None
        if old["token"][0] != offer["token"][0] or old["view"] != offer["view"]:
            return "different_view"
        dt = (offer["ms"] - old["ms"]) / 1000
        if dt <= 0:
            return "discontinuity"
        end = old["points"][1]
        origin, target = offer["points"]
        if _response(old["points"], origin)["status"] != "response":
            return "insufficient_response"
        x, y, r, b = old["area"]
        size = math.hypot(r - x, b - y)
        prediction = [z + dt * v for z, v in zip(end, old["velocity"])]
        # An unrelated motion can briefly become the only visible track.
        # The prediction only vetoes an inconsistent offer; it never supplies a point.
        return None if dt > 1.5 or math.dist(prediction, target) < size else "inconsistent_target"

    def observe(self, image, state, clock, speech=None):
        from freefall.perception.viewports import analyze_views
        from freefall.perception.reticles import detect

        pause = self._speech_guard(speech)
        if not self.enabled or state.get("reset") or state["phase"] == "baseline":
            self.prior = None
            self._feedback(state, "discontinuity")
            return self._reject(state, "discontinuity" if self.enabled else "not_authorized")
        if pause and self._pending_feedback is None:
            return self._reject(state, pause, revision=getattr(speech, "revision", None))
        layout = analyze_views(image, state)
        view = select_view(layout, self.plan)
        signature = tuple(view["box"]) if view else None
        if signature != self.last:
            # Losing a caption is not positive feedback. The old drag remains
            # a veto only, never an input location for another view.
            self.log(event="aim_view", seq=state["seq"], box=signature)
            self.last = signature
        if view is None:
            self._feedback(state, "no_view")
            return self._reject(state, "no_view")
        if self._pending_feedback and self._pending_feedback["view"] != signature:
            self._feedback(state, "different_view")
            return self._reject(state, "different_view")
        data = self.motion.feed(image, state["ms"], seq=state["seq"], epoch=state["epoch"], box=view["box"])
        conflict = self._competition.observe(image, state, layout["views"], reset=data["reset"])
        if conflict:
            if self._multiple:
                self._hold = "order_unverified" if self._multiple["ordered"] else "wait_unverified"
            self._feedback(state, "spatial_competition")
            return self._reject(state, "spatial_competition", view=conflict)
        if data["reset"]:
            self._feedback(state, "motion_reset")
            return self._reject(state, "motion_reset")
        tracks = data["tracks"]
        if self._multiple and len(tracks) > 1:
            viable = [
                r for r in tracks if r["confidence"] >= 0.65 and r["samples"] >= 3 and _inside(signature, r["center"])
            ]
            if len(viable) > 1:
                self._hold = "order_unverified" if self._multiple["ordered"] else "wait_unverified"
                pause = self._hold
        if len(tracks) != 1 and self._pending_feedback is None:
            return self._reject(state, pause or ("multiple_tracks" if tracks else "no_track"))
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
        age = clock() - state["ms"]
        if self._pending_feedback:
            valid = _anchors(view, anchors)
            if not 0 <= age <= 150:
                self._feedback(state, "stale")
            elif len(valid) != 1:
                self._feedback(state, "multiple_anchors" if valid else "no_anchor")
            else:
                self._feedback(state, center=valid[0]["center"])
        if pause:
            return self._reject(state, pause, revision=getattr(speech, "revision", None))
        result, reason = _displacement(view, anchors, tracks, self.plan["lead"], age)
        if not result:
            return self._reject(state, reason)
        token = state["epoch"], result["id"]
        if token in self.sent:
            return self._reject(state, "already_sent")
        result.update(token=token, view=signature, seq=state["seq"], ms=state["ms"], velocity=tracks[0]["velocity"])
        if reason := self._veto(result):
            return self._reject(state, reason)
        return result
