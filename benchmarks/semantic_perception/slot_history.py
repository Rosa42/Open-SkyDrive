"""Link earlier callouts to a later grid using only observed visual identities.

One instance per stream. A verified camera pause can retain candidate facts.
Each fact must still rebind on the current grid before it can be used.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json
import re

import cv2 as cv
import numpy as np

from freefall.perception.axis_binding import TagMatcher
from freefall.perception.symbol_memory import SymbolMemory

if __package__:
    from . import slot_peer
    from .slot_fade import redundant_exit
else:
    import slot_peer
    from slot_fade import redundant_exit


@dataclass
class _Observation:
    sequence: int
    ms: float
    content: dict
    tag: object
    proof: dict | None
    geometry: tuple | None = None
    peer: tuple | None = None


def _key(row):
    return json.dumps(row, sort_keys=True, allow_nan=False)


def _same_illustration(first, second):
    """Require agreement of both the interior texture and its edges after scaling."""
    a, b = [cv.resize(p, (72, 48), interpolation=cv.INTER_AREA) for p in (first, second)]
    if np.max(np.abs(a.mean(axis=(0, 1)) - b.mean(axis=(0, 1)))) > 50:
        return False
    a, b = a[5:-5, 5:-5], b[8:-8, 8:-8]
    if min(p.std(axis=(0, 1)).max() for p in (a, b)) < 6:
        return False
    if cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED).max() < 0.90:
        return False
    a, b = [cv.morphologyEx(p, cv.MORPH_GRADIENT, None).max(axis=2) for p in (a, b)]
    return cv.matchTemplate(a, b, cv.TM_CCOEFF_NORMED).max() >= 0.75


def _entrance(evidence, index):
    """A smaller introductory image can be redundant. It never counts as support."""
    first, value = evidence[index]
    if value["kind"] != "request" or index + 2 >= len(evidence):
        return False
    if any(other["uid"] == value["uid"] for _, other in evidence[:index]):
        return False
    (a, one), (b, two) = evidence[index + 1 : index + 3]
    if (
        one.get("tag") is None
        or one != two
        or one != dict(value, tag=one["tag"])
        or not first.sequence < a.sequence < b.sequence
        or not 0 < b.ms - first.ms <= 2500
        or a.tag is None
        or b.tag is None
    ):
        return False
    for small, x, y in zip(first.tag.shape[:2], a.tag.shape[:2], b.tag.shape[:2]):
        if not 0.65 <= small / min(x, y) <= 0.92 or min(x, y) < 0.95 * max(x, y):
            return False
    return all(_same_illustration(first.tag, other.tag) for other in (a, b))


def _clipped_read(evidence, grid, axes):
    """Reject an OCR fragment, never a complete but inconvenient constraint."""
    times = axes.get("times", ())
    axis = axes.get("time_axis")
    shape = grid.get("shape", ())
    boxes = axes.get("time_boxes", ())
    if (
        axis not in ("row", "col")
        or len(shape) != 2
        or len(times) != shape[0 if axis == "row" else 1]
        or len(times) < 2
        or len(set(times)) != len(times)
        or len(boxes) != len(times)
        or not all(boxes)
        or axes.get("repaired_indices") != []
    ):
        return None
    candidates = [
        (obs, row)
        for obs, row in evidence
        if row["kind"] == "request"
        and len(row.get("excluded_times", ())) == 1
        and row["excluded_times"][0] not in times
    ]
    if len(candidates) != 1:
        return None
    suspect, row = candidates[0]
    proof = suspect.proof
    if not proof or not proof["clipped"] or not re.fullmatch(r"\d\.\d\d", proof["raw"]):
        return None
    suffix = proof["raw"].replace(".", ":")
    if row["excluded_times"] != ["0" + suffix]:
        return None
    # Compare only complete readings of the same current subject, tag and
    # predicate. A revision or a switch to another subject breaks the run.
    full = [value for value in times if value[1:] == suffix]
    if len(full) != 1 or proof["patch"].std() < 10:
        return None
    target = dict(row, excluded_times=full)
    corroborated = set()
    start = next(i for i, (obs, _) in enumerate(evidence) if obs is suspect)
    for obs, other in evidence[start + 1 :]:
        if other != target or obs.ms - suspect.ms > 2500:
            break
        sibling = obs.proof
        if not sibling or sibling["clipped"]:
            continue
        # Keep the OCR literal. Only a complete, visually checked clock can
        # corroborate the same axis value despite a misread separator.
        if sibling["raw"] != full[0] and not (
            sibling.get("verified_clock") == full[0] and sibling["raw"] == full[0].replace(":", ".")
        ):
            continue
        patch = sibling["patch"][2:-2, 3:-3]
        if patch.std() < 10 or cv.matchTemplate(proof["patch"], patch, cv.TM_CCOEFF_NORMED).max() < 0.92:
            return None
        corroborated.add(obs.sequence)
    return suspect if len(corroborated - {suspect.sequence}) >= 2 else None


class Callouts:
    def __init__(self, *, lifetime=120_000, capacity=144):
        self.lifetime = lifetime
        self.capacity = capacity
        self.icons = SymbolMemory(ttl_ms=lifetime, capacity=capacity * 2)
        self.reset()

    def reset(self):
        self.rows = []
        self.icons.reset()
        self.fault = None
        self.latest = self.epoch = None
        self.descriptor_epoch = None
        self.peer_audio = None

    def _discard_peers(self):
        self.peer_audio = None
        for row in self.rows:
            row.peer = None

    def resume(self, previous, current):
        """Only called after the owner independently verified stream continuity."""
        if (
            not self.rows
            or self.fault
            or previous != self.epoch
            or previous[1] != self.descriptor_epoch
            or current != (previous[0], previous[1] + 1)
        ):
            return False
        self.epoch = current
        self._discard_peers()
        return True

    def _step(self, sample, audio):
        if self.epoch != (sample.stream, sample.epoch):
            self.reset()
            self.epoch = sample.stream, sample.epoch
            self.descriptor_epoch = sample.epoch
            if type(audio) is int and audio >= 0:
                self.peer_audio = audio
        if self.peer_audio is not None and (type(audio) is not int or audio != self.peer_audio):
            self._discard_peers()
        if self.latest and (sample.seq <= self.latest[0] or sample.ms <= self.latest[1]):
            self.fault = "out_of_order"
        if self.rows and sample.ms - self.rows[0].ms >= self.lifetime:
            self.fault = "stale"
        self.latest = sample.seq, sample.ms
        return not self.fault

    def add(self, sample, clauses, *, proofs=None, audio=None):
        if not self._step(sample, audio) or not clauses:
            return 0
        if len(self.rows) + len(clauses) > self.capacity:
            self.fault = "overflow"
            return 0
        boxes = []
        for row in clauses:
            if row.get("subject") is not None:
                boxes.append(row["subject"])
            if row.get("relation"):
                boxes.append(row["relation"]["other"])
        found = self.icons.remember(sample.image, sample.ms, self.descriptor_epoch, sample.seq, boxes=boxes)
        if found["status"] != "observed":
            self.fault = found["status"]
            return 0
        ids = {tuple(s["box"]): s["id"] for s in found["symbols"]}
        count = 0
        for i, clause in enumerate(clauses):
            row = deepcopy(clause)
            subject = row.pop("subject", None)
            row["uid"] = ids.get(tuple(subject)) if subject is not None else None
            if row["uid"] is None and row["kind"] != "closed":
                if row["kind"] == "change":
                    self.fault = "unresolved_revision"
                continue
            peer = None
            if row.get("relation"):
                rel = row["relation"]
                if row["kind"] == "request" and self.peer_audio is not None:
                    peer = slot_peer.capture(sample.image, rel["other"])
                rel["other"] = ids.get(tuple(rel["other"]))
                if rel["other"] is None:
                    if row["kind"] == "change":
                        self.fault = "unresolved_revision"
                    continue
            tag = geometry = None
            if row.get("tag") is not None:
                x, y, r, b = row.pop("tag")
                if not (0 <= x < r <= sample.image.shape[1] and 0 <= y < b <= sample.image.shape[0]):
                    if row["kind"] in ("closed", "change"):
                        self.fault = "unresolved_revision"
                    continue
                tag = sample.image[y:b, x:r].copy()
                if subject is not None and row["kind"] == "request":
                    geometry = sample.epoch, tuple(subject), (x, y, r, b)
            proof = proofs[i] if proofs and len(proofs) == len(clauses) else None
            self.rows.append(_Observation(sample.seq, sample.ms, row, tag, proof, geometry, peer))
            count += 1
        return count

    def bind(self, sample, grid, axes, *, audio=None):
        """Require two independent samples per fact, preserving update order."""
        if not self._step(sample, audio):
            return dict(status=self.fault, records=[])
        if not self.rows:
            return dict(status="empty", records=[])
        if grid.get("member_status") != "observed" or axes.get("status") != "observed":
            return dict(status="missing_layout", records=[])
        members = [tuple(rect) for rect in grid["members"]]
        if len(set(members)) != len(members) or len(members) < 2:
            return dict(status="ambiguous", records=[])
        result = self.icons.match(sample.image, sample.ms, self.descriptor_epoch, sample.seq, boxes=members)
        matches = {
            item["source"]["id"]: members.index(tuple(item["box"]))
            for item in result["matches"]
            if item["status"] == "matched"
        }
        evidence = []
        unmatched = 0
        match_tag = None
        tags = {}

        def label(item):
            nonlocal match_tag
            if id(item) not in tags:
                if match_tag is None:
                    match_tag = TagMatcher(sample.image, axes)
                h, w = item.tag.shape[:2]
                tags[id(item)] = match_tag(item.tag, (0, 0, w, h))
            return tags[id(item)]

        # Extra registration cannot resolve other missing identities or
        # uncertain axis tags. Require those to stand on their own first.
        peers = {}
        if (
            self.peer_audio is not None
            and any(row.peer and row.content["relation"]["other"] not in matches for row in self.rows)
            and all(row.content["uid"] is None or row.content["uid"] in matches for row in self.rows)
            and all(label(row) is not None for row in self.rows if row.tag is not None)
        ):
            peers = slot_peer.verify(self.rows, sample, members, result, matches)
        for item in self.rows:
            row = deepcopy(item.content)
            if row["uid"] is not None:
                row["uid"] = matches.get(row["uid"])
                if row["uid"] is None:
                    unmatched += 1
                    continue
            if row.get("relation"):
                rel = row["relation"]
                other = rel["other"]
                rel["other"] = matches.get(other, peers.get(other) if item.peer else None)
                if rel["other"] is None or rel["other"] == row["uid"]:
                    unmatched += 1
                    continue
            if item.tag is not None:
                row["tag"] = label(item)
            evidence.append((item, row))
        unknown = [i for i, (_, row) in enumerate(evidence) if "tag" in row and row["tag"] is None]
        for i in unknown:
            if not unmatched and _entrance(evidence, i):
                continue
            if not unmatched and len(unknown) == 1 and redundant_exit(evidence, i, match_tag):
                first, second = evidence[i - 2][0], evidence[i - 1][0]
                if _same_illustration(first.tag, second.tag) and _same_illustration(second.tag, first.tag):
                    continue
            unmatched += 1
        evidence = [(item, row) for item, row in evidence if "tag" not in row or row["tag"] is not None]
        # Count distinct frames, not duplicates from the same source image.
        # A later revision cannot borrow support across an intervening change.
        records, pending = [], {}
        counts = Counter()
        clipped = None if unmatched else _clipped_read(evidence, grid, axes)
        for observation, row in evidence:
            if observation is clipped:
                continue
            seq = observation.sequence
            key = (row["uid"], row["kind"]) if row["uid"] is not None else _key(row)
            prior = pending.get(key)
            if prior and prior[1] != row:
                if prior[2] < 2:
                    return dict(status="conflicting_read", records=[])
                prior = None
            count = 1 if not prior else prior[2] + int(seq != prior[0])
            pending[key] = seq, row, count
            if count == 2 and (not prior or prior[2] == 1):
                records.append(row)
                counts[row["kind"]] += 1
        reason = "observed"
        if unmatched:
            reason = "unmatched_reference"
        elif not records or any(count < 2 for _, _, count in pending.values()):
            reason = "unconfirmed"
        return dict(
            status=reason, records=records if reason == "observed" else [], unmatched=unmatched, counts=dict(counts)
        )
