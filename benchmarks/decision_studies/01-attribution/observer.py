"""Pixel-only observers. No scene module, evaluator keys, paths or rendering palette."""
from dataclasses import dataclass
from math import dist, hypot

import cv2 as cv
import numpy as np


@dataclass(frozen=True)
class Goal:
    rank: int       # 1-based ordinal in first view, increasing along axis
    axis: int       # 0 left to right, 1 top to bottom
    region: int     # ordinal along perpendicular axis
    direction: str


def change(series):
    if len(series) < 4 or None in series:
        return None
    stable = [a for a, b in zip(series, series[1:]) if a == b]
    if not stable:
        return None
    for a, b in zip(stable, stable[1:]):
        if a != b:
            return "enter" if b else "leave"
    return "steady"


def decide(event, request):
    if event is None:
        return "unknown"
    return "confirm" if event == request else "observe"


def center(b):
    return ((b[0]+b[2])/2, (b[1]+b[3])/2)


def relative(box, ref):
    return tuple(x-y for x, y in zip(center(box), center(ref)))


def contains(box, ref):
    x, y = center(box)
    return ref[0] < x < ref[2] and ref[1] < y < ref[3]


@dataclass(eq=False)
class Patch:
    box: tuple
    descriptor: np.ndarray


def feature(contrast, box):
    x, y, r, b = box
    small = cv.resize(contrast[y:b, x:r], (16, 12), interpolation=cv.INTER_AREA)
    return Patch(box, cv.normalize(small, None, 0, 1, cv.NORM_MINMAX, cv.CV_32F))


def components(img, threshold, low, high):
    count, _, stats, _ = cv.connectedComponentsWithStats(cv.compare(img, threshold, cv.CMP_GT))
    boxes = []
    for x, y, w, h, area in stats[1:count].tolist():
        if min(w, h) >= 4 and low <= area / img.size <= high:
            boxes.append((x, y, x+w, y+h))
    return boxes


def detect(image, axis):
    # Relative contrast tiers, no known color or shape. Assumes an exposed canvas edge.
    rim = np.concatenate([image[0], image[-1], image[:, 0], image[:, -1]])
    contrast = cv.absdiff(image, float(np.median(rim)))
    amplitude = float(contrast.max())
    large = components(contrast, amplitude*.14, .075, 1)
    small = components(contrast, amplitude*.56, .0006, .065)
    large.sort(key=lambda b: center(b)[1-axis])
    small.sort(key=lambda b: center(b)[axis])
    return [feature(contrast, b) for b in small], large


def appearance(a, b):
    return cv.norm(a.descriptor, b.descriptor, cv.NORM_L1) / a.descriptor.size


def at(items, rank):
    return items[rank-1] if 0 < rank <= len(items) else None


def match_local(origin, items, ref, strict):
    first, first_ref = origin
    start = relative(first.box, first_ref)
    viable = [(appearance(first, o), dist(start, relative(o.box, ref)), i)
              for i, o in enumerate(items)]
    if not viable:
        return None, "no_candidates"
    best = min(d for d, _, _ in viable)
    if best > .20:
        return None, "appearance_lost"
    ties = sorted((s, i) for d, s, i in viable if d <= best + .025)
    if len(ties) > 1 and (strict or ties[0][0] == ties[1][0]):
        return None, "appearance_tie"
    return items[ties[0][1]], None


def associate(previous, owner, old_ref, items, ref, diagonal):
    """Match all patches one-to-one, nearest low-cost pair first, in reference coordinates."""
    if len(previous) != len(items):
        return None, "candidate_count_changed"
    edges = []
    for i, old in enumerate(previous):
        for j, cur in enumerate(items):
            d = appearance(old, cur)
            if d <= .20:
                movement = dist(relative(old.box, old_ref), relative(cur.box, ref)) / diagonal
                edges.append((d + .22 * movement, i, j))
    edges.sort()
    while edges:
        cost, i, j = edges[0]
        # No scan-order tie breaks between nearly equivalent assignments.
        if any(c <= cost+.006 and (a == i or b == j) for c, a, b in edges[1:]):
            return None, "association_tie"
        if previous[i] is owner:
            return items[j], None
        edges = [e for e in edges if e[1] != i and e[2] != j]
    return None, "no_correspondence"


class Reader:
    def __init__(self, mode, goal):
        if mode not in ("snapshot", "motion", "local", "unique", "adjacent", "guarded", "track", "wrong"):
            raise ValueError(mode)
        self.mode = mode
        self.goal = goal
        self.previous = self.refs = self.owner = self.origin = self.error = None
        self.times = (-1, -1)
        self.series = []

    def feed(self, image, captured, available):
        return self._step(image, captured, available)

    def _step(self, image, captured, available, *, diagnostic=False, box=None):
        if captured <= self.times[0] or captured > available or available <= self.times[1]:
            raise ValueError("out-of-order delivery")
        self.times = captured, available
        goal = self.goal
        items, refs = detect(image, goal.axis)
        ref = at(refs, goal.region)
        initial = self.previous is None
        new = refs if initial else [b for b in refs if not any(
            dist(center(b), center(a)) < .1*hypot(*image.shape) for a in self.refs)]
        lost = not initial and len(items) < len(self.previous)
        err = None
        obj = None
        if diagnostic:
            obj = Patch(box, None) if box else None
            if not obj or not ref:
                err = "missing_box_or_reference"
        elif self.mode == "snapshot":
            obj = at(items, goal.rank)
            if obj is None or ref is None:
                err = "missing_ordinal"
        elif self.error and self.mode in ("track", "wrong", "adjacent", "guarded"):
            err = self.error
        elif not ref:
            err = "missing_reference"
        elif initial:
            rank = goal.rank
            if self.mode == "wrong" and items and rank <= len(items):
                rank = rank % len(items)+1
            obj = at(items, rank)
            if not obj:
                err = "missing_subject"
            else:
                self.origin = (obj, ref)
        elif not self.origin:
            err = "no_initial_evidence"
        elif self.mode == "motion":
            # Local displacement against the opening crop only. No moving reference.
            ref = self.origin[1]
            obj, err = match_local(self.origin, items, ref, False)
        elif self.mode in ("local", "unique"):
            obj, err = match_local(self.origin, items, ref, self.mode == "unique")
        elif self.mode == "guarded" and (len(self.previous) != len(items) or len(self.refs) != len(refs)):
            err = "candidate_count_changed"
        elif self.mode in ("adjacent", "guarded"):
            obj, err = match_local((self.owner, at(self.refs, goal.region)), items, ref, False)
        elif len(self.refs) != len(refs):
            err = "reference_discontinuous"
        else:
            obj, err = associate(self.previous, self.owner, at(self.refs, goal.region),
                                 items, ref, hypot(*image.shape))
        picked = obj.box if obj else None
        side = contains(picked, ref) if picked and ref else None
        self.series.append(side)
        if self.mode == "snapshot" and not diagnostic:
            event = ("enter" if side else "leave") if side is not None else None
        else:
            event = change(self.series)
        self.previous, self.refs, self.owner, self.error = items, refs, obj, err
        return dict(source="box_diagnostic" if diagnostic else "pixels",
                    captured=captured, available=available, valid_through=captured+60,
                    candidates=[o.box for o in items], regions=refs,
                    new_regions=new, occlusion_possible=lost,
                    subject=picked, reference=ref, certain=not err,
                    reason=err or ("incomplete_history" if event is None else None),
                    relative=relative(picked, ref) if side is not None else None,
                    relation=side, event=event, decision=decide(event, goal.direction))


class BoxDiagnostic(Reader):
    """Separate entry point. Current visible subject box only, never supply event or reference."""
    def __init__(self, goal):
        super().__init__("track", goal)

    def with_visible_subject(self, image, captured, available, box):
        return self._step(image, captured, available, diagnostic=True, box=box)
