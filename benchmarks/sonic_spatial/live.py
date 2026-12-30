"""Bounded local perception. One producer, two independent single-consumer workers."""

from collections import deque
from dataclasses import dataclass
import sys
from threading import Condition, Event, Lock, Thread
from time import perf_counter

import numpy as np

from regions import clusters
from stream import Stream, relation_rows
from tower import HERE, region

sys.path.insert(0, str(HERE.parents[1] / "src"))
from freefall.perception.stream import ChangeStream  # noqa: E402


class Latest:
    """One pending item. A late consumer samples once, never catches up in a burst."""

    def __init__(self, hz):
        if not np.isfinite(hz) or hz <= 0:
            raise ValueError("positive frequency required")
        self.interval = 1 / hz
        self.cv = Condition()
        self.item = None
        self.closed = False
        self.replaced = self.cancelled = 0

    def offer(self, item):
        with self.cv:
            if not self.closed:
                self.replaced += int(self.item is not None)
                self.item = item
                self.cv.notify()

    def close(self):
        with self.cv:
            self.closed = True
            self.cancelled += int(self.item is not None)
            self.item = None
            self.cv.notify_all()

    def __iter__(self):
        due = 0.0
        while True:
            with self.cv:
                while not self.closed:
                    delay = due - perf_counter()
                    if self.item is not None and delay <= 0:
                        break
                    self.cv.wait(None if self.item is None else delay)
                if self.closed:
                    return
                item, self.item = self.item, None
                t = perf_counter()
                due = due + self.interval if t - due < self.interval * 0.5 else t + self.interval
            yield item


@dataclass(frozen=True)
class View:
    state: dict
    signatures: dict
    revisions: dict


def encode(model, menu, view, image):
    """One forward pass irrespective of number of regions. No label file needed."""
    items = view.state["objects"]
    boxes = [o["bounds"] for o in items]
    features, tr, timings = model.forward(image)
    visual = region(features, "Slots", boxes, tr)
    semantic = region(features, "LM", boxes, tr)
    if not (np.isfinite(visual).all() and np.isfinite(semantic).all()):
        raise ValueError("invalid model output")
    groups = clusters(visual)
    out = {}
    for j, obj in enumerate(items):
        top = None
        if menu:
            names, z = menu
            scores = z @ semantic[j]
            a, b = np.argsort(-scores)[:2]
            gap = float(scores[a] - scores[b])
            top = dict(top=names[a], gap=round(gap, 4), defer=gap < 0.03)
        out[obj["id"]] = (visual[j], semantic[j], groups[j], top)
    return out, timings


def compatible(src, dst, ident):
    if src.revisions[ident] != dst.revisions.get(ident):
        return False
    return float(np.abs(src.signatures[ident] - dst.signatures[ident]).mean()) < 12


class Fusion:
    """Called under one lock. Geometry always comes from the newest tracked view."""

    def __init__(self):
        self.pixel_epoch = None
        self.view = self.packet = self.source = None
        self.features = {}

    def reset(self, epoch):
        if epoch != self.pixel_epoch:
            self.pixel_epoch = epoch
            self.view = self.packet = self.source = None
            self.features = {}

    def update(self, state, signatures):
        if state["pixel_epoch"] != self.pixel_epoch:
            return None
        if self.view and state["epoch"] != self.view.state["epoch"]:
            self.view = self.source = None
            self.features = {}
        prior = self.view
        revisions = {}
        for ident, sig in signatures.items():
            # A change and return during inference must still revoke the old binding.
            if prior and ident in prior.signatures and np.abs(sig - prior.signatures[ident]).mean() < 12:
                revisions[ident] = prior.revisions[ident]
            else:
                revisions[ident] = state["seq"]
        self.view = View(state, signatures, revisions)
        if self.source:
            self.features = {i: v for i, v in self.features.items() if compatible(self.source, self.view, i)}
        return self.view

    def attach(self, source, features, now):
        if (
            not self.view
            or source.state["pixel_epoch"] != self.pixel_epoch
            or source.state["epoch"] != self.view.state["epoch"]
        ):
            return "epoch"
        if self.source and source.state["seq"] <= self.source.state["seq"]:
            return "order"
        if now > source.state["ms"] + 500:
            return "expired"
        valid = {i: v for i, v in features.items() if compatible(source, self.view, i)}
        if not valid:
            return "identity"
        self.source, self.features = source, valid
        return "ok"

    def publish(self, clock, reason):
        state = self.view.state
        objects = [o.copy() for o in state["objects"]]
        for obj in objects:
            if obj["id"] in self.features:
                _, _, cluster, candidate = self.features[obj["id"]]
                obj.update(
                    feature_seq=self.source.state["seq"],
                    feature_ms=self.source.state["ms"],
                    cluster=cluster,
                    candidate=candidate,
                )
        result = dict(
            state,
            objects=objects,
            reason=reason,
            relations=relation_rows(objects),
            events=state["events"] if reason == "position" else [],
        )
        now = clock()
        if self.features and now > self.source.state["ms"] + 500:
            self.features = {}
            return self.publish(clock, reason)
        # Never prolong geometry TTL because a late model finished.
        if now > state["expires_ms"]:
            self.packet = None
            self.features = {}
            self.source = None
            return None
        result["published_ms"] = now
        self.packet = result
        return result


class Live:
    """Feed ordered BGR frames. Images must remain immutable. Clock in source milliseconds."""

    def __init__(self, model, menu, clock, *, hz=5, track_hz=30, period=4, capacity=128, record=None, warm=False):
        if capacity < 1:
            raise ValueError("empty event buffer")
        self.clock, self.model, self.menu = clock, model, menu
        self.record = record or (lambda channel, packet: None)
        self.watch = ChangeStream("live", motion=False)
        self.tracker = Stream("live", period, compact=True)
        self.positions, self.semantic = Latest(track_hz), Latest(hz)
        self.fusion = Fusion()
        self.lock = Lock()
        self.events = deque(maxlen=capacity)
        self.overflow = 0
        self.failures = []
        self.ready = Event()
        self.warm = warm
        self.warmup = None
        self.threads = [Thread(target=self._run, args=(job,)) for job in (self._track, self._infer)]

    def _run(self, job):
        try:
            job()
        except Exception as exc:
            self.failures.append(exc)
            self.positions.close()
            self.semantic.close()
            self.ready.set()

    def __enter__(self):
        for thread in self.threads:
            thread.start()
        self.ready.wait()
        if self.failures:
            self.__exit__(None, None, None)
        return self

    def __exit__(self, *args):
        self.positions.close()
        self.semantic.close()
        for t in self.threads:
            t.join()
        if self.failures and not args[0]:
            raise self.failures[0]

    def feed(self, image, seq, ms):
        if self.failures:
            raise self.failures[0]
        change = self.watch.feed(image, ms, seq=seq)
        with self.lock:
            self.fusion.reset(change["epoch"])
            change["published_ms"] = self.clock()
            if change["recent"] or change["events"] or change["middle_only"]:
                self.overflow += int(len(self.events) == self.events.maxlen)
                self.events.append(change)
        self.positions.offer((image, seq, ms, change["epoch"]))
        return change

    def drain(self):
        with self.lock:
            items = list(self.events)
            self.events.clear()
            return items

    def latest(self):
        """Consumers must check again at use time. Returned data is read-only by convention."""
        with self.lock:
            p = self.fusion.packet
            now = self.clock()
            if self.failures or not p or now > p["expires_ms"]:
                return None, {}
            if self.fusion.features and now > self.fusion.source.state["ms"] + 500:
                p = self.fusion.publish(self.clock, "expiry")
            return (p, {i: v[:2] for i, v in self.fusion.features.items()}) if p else (None, {})

    def _track(self):
        step = 0
        prior_epoch = None
        for image, seq, ms, epoch in self.positions:
            start = self.clock()
            # Intentional sampling is independent of the upstream missing-frame detector.
            step += 1 + int(prior_epoch is not None and epoch != prior_epoch)
            prior_epoch = epoch
            state = self.tracker.feed(image, step, ms)
            state.update(seq=seq, pixel_epoch=epoch, started_ms=start)
            signatures = {t["id"]: t["last"] for t in self.tracker.tracks}
            with self.lock:
                view = self.fusion.update(state, signatures)
                packet = self.fusion.publish(self.clock, "position") if view else None
                if packet and signatures:
                    self.semantic.offer((view, image))
            if packet:
                self.record("states", packet)
            else:
                self.record("rejected_positions", dict(seq=seq, ms=ms, ended_ms=self.clock()))

    def _infer(self):
        if self.warm:
            # Capture and replay on the very same single inference thread.
            _, _, self.warmup = self.model.forward(np.zeros((400, 640, 3), np.uint8))
        self.ready.set()
        for view, image in self.semantic:
            src = view.state
            start = self.clock()
            with self.lock:
                current = self.fusion.view
                if (
                    not current
                    or src["pixel_epoch"] != self.fusion.pixel_epoch
                    or current.state["epoch"] != src["epoch"]
                    or start > src["expires_ms"]
                ):
                    current = None
            if current is None:
                self.record("skipped", dict(seq=src["seq"], ms=src["ms"], started_ms=start))
                continue
            features, timings = encode(self.model, self.menu, view, image)
            done = self.clock()
            with self.lock:
                status = self.fusion.attach(view, features, done)
                packet = self.fusion.publish(self.clock, "semantic") if status == "ok" else None
                if status == "ok" and not (packet and self.fusion.features):
                    status = "geometry_expired" if not packet else "expired"
                record = dict(
                    seq=src["seq"],
                    ms=src["ms"],
                    started_ms=start,
                    done_ms=done,
                    model=timings,
                    status=status,
                    candidates=len(features),
                    attached=len(self.fusion.features) if status == "ok" else 0,
                    published_ms=packet["published_ms"] if status == "ok" else None,
                )
            if status == "ok":
                self.record("states", packet)
            self.record("calls", record)
