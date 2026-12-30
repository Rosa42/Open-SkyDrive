"""Link earlier callouts to a later grid using only observed visual identities.

One instance per stream. No item names, menu choices or coordinates survive
an epoch boundary. Unknown and unstable evidence is never an empty constraint.
"""

from __future__ import annotations

from collections import Counter
from copy import deepcopy
from dataclasses import dataclass
import json

from freefall.perception.axis_binding import match_tag
from freefall.perception.symbol_memory import SymbolMemory


@dataclass
class _Observation:
    sequence: int
    ms: float
    content: dict
    tag: object


def _key(row):
    return json.dumps(row, sort_keys=True, allow_nan=False)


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

    def _step(self, sample):
        if self.epoch != (sample.stream, sample.epoch):
            self.reset()
            self.epoch = sample.stream, sample.epoch
        if self.latest and (sample.seq <= self.latest[0] or sample.ms <= self.latest[1]):
            self.fault = "out_of_order"
        if self.rows and sample.ms - self.rows[0].ms >= self.lifetime:
            self.fault = "stale"
        self.latest = sample.seq, sample.ms
        return not self.fault

    def add(self, sample, clauses):
        if not self._step(sample) or not clauses:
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
        found = self.icons.remember(sample.image, sample.ms, sample.epoch, sample.seq, boxes=boxes)
        if found["status"] != "observed":
            self.fault = found["status"]
            return 0
        ids = {tuple(s["box"]): s["id"] for s in found["symbols"]}
        count = 0
        for clause in clauses:
            row = deepcopy(clause)
            subject = row.pop("subject", None)
            row["uid"] = ids.get(tuple(subject)) if subject is not None else None
            if row["uid"] is None and row["kind"] != "closed":
                continue
            if row.get("relation"):
                rel = row["relation"]
                rel["other"] = ids.get(tuple(rel["other"]))
                if rel["other"] is None:
                    continue
            tag = None
            if row.get("tag") is not None:
                x, y, r, b = row.pop("tag")
                if not (0 <= x < r <= sample.image.shape[1] and 0 <= y < b <= sample.image.shape[0]):
                    continue
                tag = sample.image[y:b, x:r].copy()
            self.rows.append(_Observation(sample.seq, sample.ms, row, tag))
            count += 1
        return count

    def bind(self, sample, grid, axes):
        """Require two independent samples per fact, preserving update order."""
        if not self._step(sample):
            return dict(status=self.fault, records=[])
        if not self.rows:
            return dict(status="empty", records=[])
        if grid.get("member_status") != "observed" or axes.get("status") != "observed":
            return dict(status="missing_layout", records=[])
        members = [tuple(rect) for rect in grid["members"]]
        if len(set(members)) != len(members) or len(members) < 2:
            return dict(status="ambiguous", records=[])
        result = self.icons.match(sample.image, sample.ms, sample.epoch, sample.seq, boxes=members)
        matches = {
            item["source"]["id"]: members.index(tuple(item["box"]))
            for item in result["matches"]
            if item["status"] == "matched"
        }
        evidence = []
        unmatched = 0
        for item in self.rows:
            row = deepcopy(item.content)
            if row["uid"] is not None:
                row["uid"] = matches.get(row["uid"])
                if row["uid"] is None:
                    unmatched += 1
                    continue
            if row.get("relation"):
                rel = row["relation"]
                rel["other"] = matches.get(rel["other"])
                if rel["other"] is None or rel["other"] == row["uid"]:
                    unmatched += 1
                    continue
            if item.tag is not None:
                h, w = item.tag.shape[:2]
                row["tag"] = match_tag(item.tag, (0, 0, w, h), sample.image, axes)
                if row["tag"] is None:
                    unmatched += 1
                    continue
            evidence.append((item.sequence, row))
        # Count distinct frames, not duplicates from the same source image.
        # A later revision cannot borrow support across an intervening change.
        records, pending = [], {}
        counts = Counter()
        for seq, row in evidence:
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
