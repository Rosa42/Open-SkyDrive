"""One-way audit of already dispatched, continuously followed regions.

Compare a frozen hypothesis with the very next measurement, never interpolate
missing samples. These observations cannot estimate the causal effect of
dragging. The comparison target is the tracker's estimate, not ground truth.
"""

from collections import Counter
from math import dist, isfinite
from freefall.perception.trajectory_forecast import Sample, Trajectory


class Review:
    def __init__(self):
        self.counters = Counter(opportunities=0, forecasts=0, matched=0, censored=0, late=0)
        self.errors = Counter()
        self.pending = None
        self.region = self.offer = self.scope = None
        self.track = Trajectory()
        self.broken = False

    def _discard(self, reason):
        if self.pending:
            self.counters["censored"] += 1
            self.counters["censor_" + reason] += 1
        self.pending = None
        self.track = Trajectory()

    def _stop(self, reason):
        self._discard(reason)
        self.scope = self.offer = self.region = None

    def record(self, e, clock):
        """Copy numeric data, without a controller reference or access to the host."""
        if self.broken:
            return
        try:
            self._record(e, clock)
        except Exception:
            # A bad audit sample must never suppress an authorized operation.
            self._stop("fault")
            self.broken = True
            self.counters["observer_fault"] = 1

    def _record(self, e, clock):
        kind = e["event"]
        if kind in ("denied", "safety_release", "end"):
            self._stop(kind)
        elif kind == "perimeter":
            self.region = (e["seq"], tuple(e["box"]), e["support"], tuple(e["point"]))
        elif kind == "proposed":
            command = e["command"]
            op = command["op"]
            if op not in ("follow", "move"):
                self._stop("other")
                return
            if op == "follow":
                self._stop("new_hold")
            elif self.offer is not None:
                self._stop("overlap")
                return
            tag = (e["proposal_id"], e["decision_id"], e["command_sha256"], e["seq"], op)
            self.offer = (
                tag,
                (e["epoch"], e["revision"], e["decision_id"]),
                e["observed_ms"],
                e["expires_ms"],
                tuple(command["points"][0]),
                command.get("target"),
            )
        elif kind == "sent" and e["op"] in ("follow", "move"):
            receipt = (e["proposal_id"], e["decision_id"], e["command_sha256"], e["seq"], e["op"])
            if self.offer is None or self.offer[0] != receipt:
                self._stop("mismatch")
                return
            tag, scope, ms, expiry, point, target = self.offer
            self.offer = None
            if not ms <= e["dispatch_ms"] <= expiry or not all(
                isfinite(v) for v in (ms, expiry, e["dispatch_ms"], *point)
            ):
                self._stop("clock")
                return
            if e["op"] == "follow":
                self.scope = (*scope, target, tag[0])
                return
            self.counters["opportunities"] += 1
            region, self.region = self.region, None
            if not self.scope or self.scope[:3] != scope or not region or region[0] != e["seq"] or region[3] != point:
                self._stop("unbound")
                return
            observed = Sample(self.scope, e["seq"], ms, region[1], region[2])
            if self.pending:
                f, sent, available = self.pending
                if not observed.follows(f.sample):
                    self._discard("continuity")
                elif available >= observed.ms:
                    self.counters["late"] += 1
                    self.pending = None
                else:
                    points = dict(velocity=f.at(ms), history=f.at(ms, history=True), hold=f.sample.center, pointer=sent)
                    self.errors.update({k: dist(p, observed.center) for k, p in points.items()})
                    self.counters["matched"] += 1
                    self.pending = None
            forecast = self.track.observe(observed)
            if forecast:
                published = clock()
                if not isfinite(published) or published < e["dispatch_ms"]:
                    self._stop("clock")
                    return
                self.pending = (forecast, point, published)
                self.counters["forecasts"] += 1

    def finish(self):
        self._stop("end")
        n = self.counters["matched"]
        return dict(self.counters, mae_px={k: round(v / n, 3) for k, v in self.errors.items()} if n else {})


def replay(rows):
    """Historical lower bound on availability only. No live timing claims."""
    review = Review()
    for e in rows:
        review.record(e, lambda e=e: e["dispatch_ms"])
    return review.finish()
