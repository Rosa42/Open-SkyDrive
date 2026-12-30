"""Closed-loop evidence for assigning a visible icon to a measured empty cell."""

from __future__ import annotations

import cv2 as cv
import numpy as np

from freefall.perception.axis_binding import TagMatcher
from freefall.perception.symbol_memory import SymbolMemory, propose_symbols

if __package__:
    from . import slot_reflow, slot_selection
else:
    import slot_reflow
    import slot_selection


def _close(a, b):
    return len(a) == len(b) and all(abs(x - y) <= 0.1 * min(a[2] - a[0], a[3] - a[1]) for x, y in zip(a, b))


def _delta(a, b, box, margin=0):
    x, y, r, d = box
    pad = round(margin * min(r - x, d - y))
    region = np.s_[max(y - pad, 0) : d + pad, max(x - pad, 0) : r + pad]
    diff = cv.absdiff(a[region], b[region])
    return float((np.max(diff, axis=2) > 38).mean())


def _cells(grid):
    return {(row["row"], row["col"]): row for row in grid["cells"]}


def _inside(rect, box):
    x, y, r, b = rect
    l, t, u, v = box
    return l <= x < r <= u and t <= y < b <= v


class Placement:
    """Never act from the click receipt alone. A new observation must verify the effect."""

    def __init__(self, sample, grid, axes, solution, version, *, partial=False):
        self.initial = self.frame = sample
        self.axes = axes
        self.grid = grid
        self.cells = _cells(grid)
        self.guards = [*axes["tag_boxes"], *axes["time_boxes"]]
        self.verified = {}
        self.solution = dict(solution)
        self.partial = partial
        self.version = version
        self.stage = "select"
        self.selected = None
        self.highlight = None
        self._outline = self._candidate = None
        self.done = set()
        self.pending = None
        self.reason = None
        self.confirm = None
        self.original = SymbolMemory()
        self.original.remember(sample.image, sample.ms, sample.epoch, sample.seq, grid["members"])
        self.source = None
        self.submitted = False
        self.row = self._reflow = None
        members = set(range(len(grid["members"])))
        if (
            not solution
            or any(type(i) is not int for i in solution)
            or not (set(solution) < members if partial else set(solution) == members)
            or len(set(solution.values())) != len(solution)
            or any(self.cells.get(c, {}).get("occupancy") != "empty" for c in solution.values())
        ):
            self.reason = "invalid_solution"

    def _layout(self, sample, grid, axes):
        return self._geometry(sample, grid, axes) and all(
            _delta(self.initial.image, sample.image, b) < 0.10 for b in self.guards
        )

    def _geometry(self, sample, grid, axes):
        if (
            grid.get("status") != "observed"
            or axes.get("status") != "observed"
            or (sample.stream, sample.epoch) != (self.initial.stream, self.initial.epoch)
            or sample.image.shape != self.initial.image.shape
            or axes["times"] != self.axes["times"]
            or axes["time_axis"] != self.axes["time_axis"]
            or grid["shape"] != self.grid["shape"]
        ):
            return False
        lookup = _cells(grid)
        return lookup.keys() == self.cells.keys() and all(
            _close(o["box"], lookup[c]["box"]) for c, o in self.cells.items()
        )

    def may_rebind(self, sample, grid, axes):
        """An overlay can affect the headers before input. Never repair an action."""
        if (
            self.reason != "layout_changed"
            or self.pending
            or self.done
            or self.selected is not None
            or self.submitted
            or self.stage != "select"
            or sample.seq <= self.frame.seq
            or not 0 < sample.ms - self.frame.ms <= 1800
            or not self._geometry(sample, grid, axes)
            or axes.get("tag_axis") != self.axes.get("tag_axis")
            or axes.get("repaired_indices")
            or self.axes.get("repaired_indices")
            or grid.get("member_status") != "observed"
        ):
            return False
        old, new = self.initial.image, sample.image
        for a, b in (
            (self.axes["time_boxes"], axes["time_boxes"]),
            (self.axes["tag_boxes"], axes["tag_boxes"]),
            (self.grid["members"], grid["members"]),
        ):
            if not a or len(a) != len(b) or not all(_close(x, y) for x, y in zip(a, b)):
                return False
        fixed = [*self.axes["time_boxes"], *self.grid["members"]]
        if any(_delta(old, new, box) > 0.04 for box in fixed):
            return False
        if any(c["occupancy"] != self.cells[k]["occupancy"] for k, c in _cells(grid).items()):
            return False
        # A clock can stay identical when the category axis has changed.
        # Demand a unique mapping in both directions, at the original index.
        for src, source, dst, target in ((old, self.axes, new, axes), (new, axes, old, self.axes)):
            match = TagMatcher(dst, target)
            if any(match(src, box) != i for i, box in enumerate(source["tag_boxes"])):
                return False
        return True

    def _placed(self, sample, box):
        # Check identity against *all* original tokens, including lookalikes.
        # A mere change of fill or the disappearance of a source is insufficient.
        icons = [b for b in propose_symbols(sample.image) if _inside(b, box)]
        if len(icons) != 1:
            return False
        candidates = self.original.match(sample.image, sample.ms, sample.epoch, sample.seq, icons)["matches"]
        ranked = sorted(candidates, key=lambda m: m["score"], reverse=True)
        return (
            len(ranked) == len(self.grid["members"]) >= 2
            and ranked[0]["status"] == "matched"
            and ranked[0]["score"] - ranked[1]["score"] >= 0.15
            and tuple(ranked[0]["source"]["box"]) == tuple(self.grid["members"][self.selected])
        )

    def _sites(self):
        if self.row:
            return self.row.frame.image, self.row.boxes, self.row.ids
        return self.initial.image, self.grid["members"], tuple(range(len(self.grid["members"])))

    def _survivors(self, sample, grid, axes):
        """When a row closes up, prove the placement and every survivor twice."""
        remaining = set(self.solution) - self.done - {self.selected}
        if self.partial or not remaining:
            return True
        originals = self.grid["members"]
        if not self.row and not self._reflow and all(
            _delta(self.initial.image, sample.image, originals[i], -0.16) <= 0.1 for i in remaining
        ):
            return True
        prior, self._reflow = self._reflow, None
        if (
            axes.get("tag_axis") != self.axes.get("tag_axis")
            or axes.get("repaired_indices")
            or any(
                len(axes[field]) != len(self.axes[field])
                or not all(_close(a, b) for a, b in zip(axes[field], self.axes[field]))
                for field in ("tag_boxes", "time_boxes")
            )
            or any(
                cell["occupancy"] != self.cells[k]["occupancy"]
                for k, cell in _cells(grid).items() if k not in self.solution.values()
            )
        ):
            return False
        candidate = slot_reflow.measure(self.initial.image, originals, sample, grid, remaining)
        if not candidate:
            return False
        if not prior or not candidate.agrees(prior, originals) or any(
            _delta(prior.frame.image, sample.image, c["box"], -0.15) > 0.04 for c in self.cells.values()
        ):
            self._reflow = candidate
            return False
        self.row = candidate
        return True

    def _measure_outline(self, sample, grid, axes, source):
        base, members, ids = self._sites()
        if (
            self.partial
            or grid.get("member_status") not in ("observed", "unknown")
            or axes.get("tag_axis") != self.axes.get("tag_axis")
            or any(
                len(axes[field]) != len(self.axes[field])
                or not all(_close(a, b) for a, b in zip(axes[field], self.axes[field]))
                for field in ("time_boxes", "tag_boxes")
            )
        ):
            return False
        if (grid["member_status"] == "observed" or grid.get("members")) and (
            len(grid["members"]) != len(members)
            or any(sum(_close(a, b) for b in grid["members"]) != 1 for a in members)
            or (not self.row and not all(_close(a, b) for a, b in zip(members, grid["members"])))
        ):
            return False
        occupied = {self.solution[i] for i in self.done}
        for key, cell in _cells(grid).items():
            expected = "occupied" if key in occupied else self.cells[key]["occupancy"]
            if cell["occupancy"] != expected:
                return False
        gallery = (self.initial.image, self.grid["members"], ids) if self.row else None
        return slot_selection.observe(base, source, sample.image, members, ids.index(self.selected), gallery=gallery)

    def _expanded(self, sample, grid, axes):
        previous, self._candidate = self._candidate, None
        if sample.ms <= self.pending[2]:
            return False
        outline = self._measure_outline(sample, grid, axes, self.source)
        if not outline:
            return False
        self._candidate = sample, outline
        if not previous:
            return False
        prior, mark = previous
        if (
            not 0 < sample.ms - prior.ms <= 1250
            or not _close(mark, outline)
            or not slot_selection.stable(prior.image, sample.image, self.grid["members"])
        ):
            return False
        self._outline = sample.ms, outline, self.source, self.pending[2]
        self._candidate = None
        return True

    def _renew_outline(self, sample, grid, axes):
        """Bind each new measurement to the original selection and its last verified neighbour."""
        stamp, old, source, sent = self._outline
        if not 0 < sample.ms - stamp <= 1250 or sample.ms - sent > 3500:
            return False
        outline = self._measure_outline(sample, grid, axes, source)
        if not outline or not _close(old, outline) or not slot_selection.stable(
            self.highlight, sample.image, self.grid["members"]
        ):
            return False
        if any(_delta(self.highlight, sample.image, c["box"], -0.15) > 0.04 for c in self.cells.values()):
            return False
        self._outline = sample.ms, outline, source, sent
        return True

    def update(self, sample, grid, axes, confirm=None):
        if self.reason or sample.seq <= self.frame.seq or sample.ms <= self.frame.ms:
            return
        if not self._layout(sample, grid, axes):
            self.reason = "layout_changed"
            return
        self.frame = sample
        cells = _cells(grid)
        if self.partial:
            # The proof covers this entire grid. A third-party fill outside
            # the fixed subset can invalidate it even if our sites are free.
            for k in self.cells.keys() - set(self.solution.values()):
                if cells[k]["occupancy"] != self.cells[k]["occupancy"]:
                    self.reason = "unexpected_occupancy"
                    return
            if not (self.pending and self.pending[0] == "assign") and (
                grid.get("member_status") != "observed"
                or len(grid["members"]) != len(self.grid["members"])
                or not all(_close(a, b) for a, b in zip(grid["members"], self.grid["members"]))
            ):
                self.reason = "changed_members"
                return
        for i, cell in self.solution.items():
            if self.pending and self.pending[0] == "assign" and i == self.selected:
                continue
            exp = "occupied" if i in self.done else "empty"
            if cells[cell]["occupancy"] != exp:
                self.reason = "unexpected_occupancy"
                return
        if self._outline and not self.pending and not self._renew_outline(sample, grid, axes):
            self.reason = "selection_lost"
            return
        if self.pending:
            role, seq, stamp = self.pending
            if sample.seq <= seq:
                return
            if sample.ms - stamp > 3500:
                self.reason = "unconfirmed"
                return
            dst = cells[self.solution[self.selected]]
            if role == "select":
                _, members, ids = self._sites()
                src = members[ids.index(self.selected)]
                if _delta(self.source, sample.image, src, 0.15) < 0.045:
                    self._candidate = None
                    return
                if (
                    self._candidate
                    or _delta(self.source, sample.image, src, -0.18) > 0.12
                    or any(
                        i != self.selected and i not in self.done and _delta(self.source, sample.image, b, 0.12) > 0.04
                        for i, b in zip(ids, members)
                    )
                ) and not self._expanded(sample, grid, axes):
                    return
                self.stage = "assign"
                self.highlight = sample.image
            elif role == "assign":
                if dst["occupancy"] != "occupied" or not self._placed(sample, dst["box"]):
                    self._reflow = None
                    return
                if not self._survivors(sample, grid, axes):
                    return
                self.done.add(self.selected)
                x, y, r, b = dst["box"]
                self.verified[x, y, r, b] = sample.image[y:b, x:r].copy()
                self.selected = None
                self.highlight = None
                self._outline = self._candidate = None
                self.stage = "select" if len(self.done) < len(self.solution) else "confirm"
                if self.partial and self.stage == "confirm":
                    self.stage = "await_constraints"
            self.pending = self.source = None
        if self.stage == "confirm" and not self.partial:
            self.confirm = confirm

    def offer(self, image, state):
        if (
            self.reason
            or self.submitted
            or (self.partial and self.stage not in ("select", "assign"))
            or self.pending
            or state.get("reset")
            or (state["stream"], state["epoch"]) != (self.frame.stream, self.frame.epoch)
            or state["seq"] < self.frame.seq
            or not 0 <= state["ms"] - self.frame.ms <= 1250
            or image.shape != self.frame.image.shape
            or any(_delta(self.frame.image, image, b) > 0.04 for b in self.guards)
            or any(
                _delta(patch, image[y:b, x:r], (0, 0, r - x, b - y)) > 0.04
                for (x, y, r, b), patch in self.verified.items()
            )
        ):
            return None
        if self.stage == "confirm":
            if not self.confirm or _delta(self.frame.image, image, self.confirm) > 0.04:
                return None
            box = self.confirm
            member = cell = dst = None
        else:
            member = min(set(self.solution) - self.done)
            if self.partial and any(
                _delta(self.initial.image, image, box, -0.15) > 0.10
                for i, box in enumerate(self.grid["members"])
                if i not in self.done and i != member
            ):
                return None
            if self.partial and any(
                _delta(self.frame.image, image, slot["box"], -0.15) > 0.04 for slot in self.cells.values()
            ):
                return None
            if self.selected is not None and self.selected != member:
                return None
            cell = self.solution[member]
            base, members, ids = self._sites()
            src = members[ids.index(member)]
            dst = self.cells[cell]["box"]
            if self.row and self.stage == "select" and not slot_selection.stable(base, image, self.grid["members"]):
                return None
            if self._outline:
                stamp, outline, _, sent = self._outline
                if (
                    self.stage != "assign"
                    or not 0 <= state["ms"] - stamp <= 1250
                    or state["ms"] - sent > 3500
                    or not slot_selection.stable(self.highlight, image, self.grid["members"])
                    or any(_delta(self.highlight, image, c["box"], -0.15) > 0.04 for c in self.cells.values())
                    or not slot_selection.registered(base, image, src, outline)
                ):
                    return None
            elif _delta(base, image, src, -0.16) > 0.1:
                return None
            if (
                self.stage == "assign"
                and (self.highlight is None or _delta(self.highlight, image, src, 0.15) > 0.04)
                or _delta(self.frame.image, image, src, 0.10) > 0.05
                or _delta(self.frame.image, image, dst) > 0.04
                or _delta(self.initial.image, image, dst, -0.15) > 0.08
            ):
                return None
            box = src if self.stage == "select" else dst
        scope = (self.version, self.frame.epoch, self.stage, member, cell, tuple(box))
        return dict(
            scope=scope, role=self.stage, member=member, cell=cell, box=box, destination=dst, partial=self.partial
        )

    def receipt(self, proposal, state):
        if self.partial and (self.stage not in ("select", "assign") or not proposal.get("partial")):
            raise ValueError("partial placement cannot confirm")
        if self.pending or proposal["role"] != self.stage or proposal["scope"][0] != self.version:
            raise ValueError("invalid placement receipt")
        if self.stage == "confirm":
            self.submitted = True
            return
        self.selected = proposal["member"]
        self.pending = self.stage, state["seq"], state["ms"]
        self.source = self.frame.image
