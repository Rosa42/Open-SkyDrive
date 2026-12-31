"""Uncached recognition of one missed mark for a pending receipt only."""

from __future__ import annotations

from dataclasses import dataclass
import re

import cv2 as cv
import numpy as np

from .field_delivery import _rows
from .field_readback import SameTable, _layout, _publication
from .field_unchanged import _current, _prior


@dataclass(frozen=True, eq=False)
class Request:
    """Only geometry and occupancy go to the vision worker. Identity is single-use per write."""

    layout: tuple
    occupied: frozenset
    target: tuple


@dataclass(frozen=True)
class Batch:
    rows: list
    request: Request
    stamp: tuple
    site: tuple | None
    value: str | None


def ink_patch(tile):
    if tile.shape[0] < 11 or tile.shape[1] < 11:
        return None
    inner = tile[2:-2, 3:-3]
    gray = cv.cvtColor(inner, cv.COLOR_BGR2GRAY)
    base = int(np.argmax(np.bincount(gray.ravel())))
    marks = cv.connectedComponentsWithStats((cv.absdiff(gray, base) > 65).astype("uint8"))[2][1:]
    glyphs = [(x, y, x + w, y + h) for x, y, w, h, area in marks if area >= 5 and h >= 3 and w < 0.85 * inner.shape[1]]
    if not glyphs:
        return None
    x, y, r, b = zip(*glyphs)
    height = max(b) - min(y)
    if height < 5:
        return None
    d = round(0.22 * height)
    return inner[max(0, min(y) - d) : max(b) + d, max(0, min(x) - d) : max(r) + d].copy()


def _crop(image, layout, site):
    _, xs, ys, _, _ = layout
    i, j = site
    return image[ys[i] : ys[i + 1], xs[j] : xs[j + 1]]


def read(normal, engine, request, sample):
    """Serial on the existing text worker. Never change its rows, cache or detector."""
    rows = normal(sample.image)
    site = value = None
    try:
        visible = _rows(rows, request.layout)
        if visible is not None and visible.keys() < request.occupied and len(visible) + 1 == len(request.occupied):
            (site,) = request.occupied.difference(visible)
            if site != request.target:
                patch = ink_patch(_crop(sample.image, request.layout, site))
                if patch is not None:
                    ((text, score),) = engine.recognize([patch])
                    if 0.92 <= score <= 1 and re.fullmatch("[0-9]{1,11}|[A-Z]", text):
                        value = text
    except Exception:
        # Keep the ordinary observations even if this optional measurement failed.
        value = None
    return Batch(rows, request, (sample.stream, sample.epoch, sample.seq, sample.ms), site, value)


class Rescan:
    """Two full, post-write readings under one lossless panel witness. No partial joins."""

    @classmethod
    def prepare(cls, proof, state, image, grid, speech, target):
        layout = _layout(grid)
        if (
            not layout
            or image is None
            or not proof.table
            or not _current(state)
            or not getattr(speech, "ready", False)
            or not hasattr(speech, "revision")
            or proof.token[0] not in ("copy", "assign", "adjust")
        ):
            return None
        prior = _prior(state, grid)
        if not prior or target not in prior[1] or prior[1][target][2]:
            return None
        self = cls()
        self.owner = proof.token, proof.seq, proof.ms
        self.revision = speech.revision
        self.expected = prior[1].copy()
        self.expected[target] = (proof.expected[proof.token[1:3]][0], True, False, False)
        self.plan = Request(layout, frozenset(k for k, v in self.expected.items() if v[0]), target)
        used = {i for c in grid["cells"] for i in c["text_ids"]}
        self.before = [dict(text=o["text"], box=tuple(o["box"])) for o in state["objects"] if o["id"] in used]
        self.geometry = None
        # Existing untranscribed ink cannot be treated as blank or used for a new value.
        self.unknown = {k: _crop(image, layout, k).copy() for k, v in self.expected.items() if not v[0] and v[1]}
        self.original = {k: _crop(image, layout, k).copy() for k in self.plan.occupied if k != target}
        self.panel = SameTable.prepare(grid)
        self.request = self.first = self.pending = None
        return self

    def begin(self, state, image):
        if not self.panel.advance(state, image, baseline=True):
            return
        if any(not np.array_equal(_crop(image, self.plan.layout, k), v) for k, v in self.unknown.items()):
            return
        self.request = self.plan

    def submit(self, state, sample, batch, accepted):
        if self.pending is not None or self.request is None:
            self.pending = self.request = None
            return
        self.pending = state["seq"], sample, batch, accepted

    def check(self, proof, image, state, speech, grid):
        if self.request is None:
            return False
        request, self.request = self.request, None
        pending, self.pending = self.pending, None
        if (
            proof.rescan is not self
            or self.owner != (proof.token, proof.seq, proof.ms)
            or not speech.ready
            or self.revision != speech.revision
            or proof.identity != (state["stream"], state["width"], state["height"], speech.discontinuities)
            or state["epoch"] != proof.epoch + 1
            or not 0 < state["ms"] - proof.ms <= 3600
            or not _current(state)
            or not self.panel.advance(state, image)
        ):
            return False
        if pending is None:
            self.request = request
            return False
        delivery, sample, batch, accepted = pending
        seq, ms = sample.seq, sample.ms
        stamp = (seq, ms)
        layout = request.layout
        measured = _layout(grid)
        if (
            state["seq"] not in (delivery, delivery + 1)
            or batch.request is not request
            or (sample.stream, sample.epoch) != (state["stream"], state["epoch"])
            or batch.stamp != (sample.stream, sample.epoch, seq, ms)
            or not proof.seq < seq < state["seq"]
            or self.panel.times.get(seq) != ms
            or not proof.ms < ms < state["ms"] <= ms + 1200
            or not measured
            or measured[0] != layout[0]
            or measured[3:] != layout[3:]
            or tuple(map(len, measured)) != tuple(map(len, layout))
            or self.geometry is not None
            and measured != self.geometry
            or not np.array_equal(self.panel.crop, self.panel._patch(state, sample.image))
        ):
            return False
        raw = _rows(batch.rows, layout)
        direct = _rows(accepted, layout)
        publication = _publication(state, grid)
        if not raw or raw != direct or not publication:
            return False
        if measured != layout:
            prior = _rows(self.before, layout)
            if (
                not prior
                or prior != _rows(self.before, measured)
                or raw != _rows(batch.rows, measured)
                or direct != _rows(accepted, measured)
                or self.unknown
            ):
                return False
        self.geometry = measured
        if publication[0] != stamp:
            # The frame is published before annotate runs. The old view
            # can veto, never count. Require this exact batch next tick.
            old, cells = publication
            prior = {k: v[0] for k, v in cells.items() if v[0]}
            if (
                self.first is None
                and cells == self.expected
                and batch.site != request.target
                and batch.value
                and prior.get(batch.site) == batch.value
            ):
                del prior[batch.site]
            if (
                delivery == state["seq"]
                and proof.seq < old[0] < seq
                and proof.ms < old[1] < ms
                and self.panel.times.get(old[0]) == old[1]
                and raw == prior
            ):
                self.pending, self.request = pending, request
            return False
        evidence = {"text": {"seq": seq, "ms": ms}}
        by_id = {o["id"]: o for o in state["objects"] if o.get("text")}
        used = [by_id[i] for c in grid["cells"] for i in c["text_ids"]]
        if any(o.get("evidence") != evidence or o.get("text_rows") or o.get("text_projection") for o in used) or any(
            o.get("evidence") != evidence for o in accepted
        ):
            return False
        cells = publication[1]
        if raw != {k: v[0] for k, v in cells.items() if v[0]}:
            return False
        if cells == self.expected and self.first is None:
            self.request = request
            return False
        site = batch.site
        if not site or not batch.value or site == request.target or site not in request.occupied:
            return False
        # Even perfect character confidence can miss a changed sign or punctuation.
        # Require exact agreement across the entire old cell, not just its crop.
        if not np.array_equal(self.original[site], _crop(image, layout, site)):
            return False
        if measured != layout:
            patch = ink_patch(_crop(image, measured, site))
            if patch is None or not np.array_equal(patch, ink_patch(_crop(image, layout, site))):
                return False
        i, j = site
        _, _, _, cols, rows = layout
        header = i in rows or j in cols
        if header and not (i == rows[0] and j not in cols and batch.value.isalpha()):
            return False
        if not header and not batch.value.isdecimal():
            return False
        if (
            cells.get(site) != ("", True, header, False)
            or self.expected[site] != (batch.value, True, header, False)
            or any(v != self.expected[k] for k, v in cells.items() if k != site)
        ):
            return False
        # Bind both semantic labels and the actual write independently. A local
        # crop cannot supply the value written or either semantic address.
        from_index = {o["id"]: o for o in used}
        ti, tj = request.target
        required = {(ti, tj), (ti, cols[-1]), (rows[-1], tj)}
        if not header:
            required.update(((i, cols[-1]), (rows[-1], j)))
        for c in grid["cells"]:
            if (c["row"], c["col"]) not in required:
                continue
            if len(c["text_ids"]) != 1:
                return False
            x, y, r, b = from_index[c["text_ids"][0]]["box"]
            l, t, u, v = c["box"]
            if not l <= x < r <= u or not t <= y < b <= v:
                return False
        if self.first is None:
            self.first = site, seq, ms
            self.request = request
            return False
        old, prev, taken = self.first
        if old != site or seq <= prev or ms <= taken:
            return False
        proof.first = prev
        return True
