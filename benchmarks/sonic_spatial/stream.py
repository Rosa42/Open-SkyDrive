"""Causal pixel-only track hypotheses with occasional optional neural keyframes."""

import cv2 as cv
import numpy as np
from regions import discover, pair_iou, clusters
from tower import region


def center(b):
    return [(b[0] + b[2]) / 2, (b[1] + b[3]) / 2]


def flows(old, new, max_corners=320):
    corners = cv.goodFeaturesToTrack(old, max_corners, 0.006, 5)
    if corners is None:
        return np.empty((0, 2)), np.empty((0, 2)), None
    config = dict(winSize=(15, 15), maxLevel=2)
    q, ok, err = cv.calcOpticalFlowPyrLK(old, new, corners, None, **config)
    back, ok2, _ = cv.calcOpticalFlowPyrLK(new, old, q, None, **config)
    valid = (
        (ok & ok2).ravel().astype(bool) & (err.ravel() < 20) & (np.linalg.norm((back - corners)[:, 0], axis=1) < 0.7)
    )
    src = corners[valid, 0]
    v = q[valid, 0] - src
    scene = None
    if len(v) >= 12:
        delta = np.median(v, axis=0)
        keep = np.linalg.norm(v - delta, axis=1) < 1.3
        if keep.mean() >= 0.65 and (np.ptp(src[keep], axis=0) > np.array(old.shape[::-1]) * 0.4).all():
            scene = delta
    return src, v, scene


def signature(gray, box):
    a, b, c, d = box
    z = cv.resize(gray[b:d, a:c], (10, 10), interpolation=cv.INTER_AREA).astype(np.float32)
    return z.ravel()


def relation_rows(objects):
    # Nearest distinct neighbour per visible track, axis gaps in screen pixels.
    if len(objects) < 2:
        return []
    xy = np.array([o["position"] for o in objects])
    dist = ((xy[:, None] - xy[None, :]) ** 2).sum(2)
    np.fill_diagonal(dist, np.inf)
    edges = set()
    results = []
    for i, j in enumerate(dist.argmin(1)):
        if (j, i) in edges:
            continue
        edges.add((i, j))
        a, b = objects[i], objects[j]
        l, t, r, d = a["bounds"]
        x, y, u, v = b["bounds"]
        results.append(
            dict(
                ids=[a["id"], b["id"]],
                delta_px=(xy[j] - xy[i]).tolist(),
                gap_px=[max(0, l - u, x - r), max(0, t - v, y - d)],
                same_cluster=(a["cluster"] == b["cluster"])
                if a["cluster"] is not None and b["cluster"] is not None and a["feature_seq"] == b["feature_seq"]
                else None,
            )
        )
    return results


class Stream:
    def __init__(self, name="local", period=3, tower=None, menu=None, *, compact=False):
        if not name or period < 1:
            raise ValueError("missing stream or invalid period")
        self.name, self.period = name, period
        self.tower, self.menu = tower, menu
        self.seq = None
        self.counter = self.epoch = 0
        self.tracks = []
        self.vectors = {}
        self.prev = None
        self.compact = compact

    def feed(self, im, seq, ms, *, key=False):
        if (
            type(seq) is not int
            or seq < 0
            or not np.isfinite(ms)
            or ms < 0
            or (self.seq is not None and (seq <= self.seq or ms <= self.ms))
        ):
            raise ValueError("sequence and time must increase")
        if im.dtype != np.uint8 or im.ndim != 3 or im.shape[2] != 3 or not im.size:
            raise ValueError("expected nonempty uint8 BGR")
        h, w = im.shape[:2]
        g = cv.cvtColor(im, cv.COLOR_BGR2GRAY)
        width = 320 if self.compact else 480
        small = cv.resize(g, (width, max(1, round(h * width / w))), interpolation=cv.INTER_AREA)
        scale = np.array([w / width, h / small.shape[0]])
        events = []
        reset = None
        if self.seq is None:
            reset = "initial"
        elif self.shape != im.shape or seq != self.seq + 1 or ms - self.ms > 120:
            reset = "discontinuity"
        elif (cv.absdiff(small, self.prev) > 30).mean() > 0.48:
            reset = "cut"
        if reset:
            self.tracks = []
            self.vectors = {}
            self.epoch += 1
            self.start = seq
            events.append(dict(kind=reset))
        scene = None
        projected = []
        signatures = []
        if self.tracks:
            src, v, scene = flows(self.prev, small, 160 if self.compact else 320)
            coords = np.array([o["bounds"] for o in self.tracks]) / np.tile(scale, 2)
            x, y = src.T
            l, t, r, d = coords.T[:, :, None]
            inside = (x >= l - 1) & (y >= t - 1) & (x <= r + 1) & (y <= d + 1)
            for track, active in zip(self.tracks, inside):
                box = track["bounds"]
                vec = v[active]
                dx = dy = 0
                reliable = False
                if len(vec) >= 3:
                    md = np.median(vec, axis=0)
                    support = np.linalg.norm(vec - md, axis=1) < 1.4
                    if support.mean() >= 0.65:
                        dx, dy = md * scale
                        reliable = True
                moved = [
                    min(bound, max(0, round(float(a + b)))) for a, b, bound in zip(box, (dx, dy, dx, dy), (w, h, w, h))
                ]
                valid = moved[2] > moved[0] and moved[3] > moved[1]
                sig = signature(g, moved) if valid else None
                change = float(np.abs(sig - track["last"]).mean()) if valid else 255
                accepted = change < 17 and (reliable or change < 4)
                projected.append((moved if valid else box, accepted))
                if accepted:
                    signatures.append(sig)
        refresh = key or not self.tracks or (seq - self.start) % self.period == 0
        if refresh:
            detected = discover(im)
            boxes = [o["box"] for o in detected]
            versions = ["contour"] * len(boxes)
        else:
            boxes = [p for p, ok in projected if ok]
            versions = ["propagated"] * len(boxes)
        desc = np.array([signature(g, b) for b in boxes] if refresh else signatures, np.float32).reshape(-1, 100)
        links = {}
        if not refresh:
            links = dict(enumerate(i for i, (_, ok) in enumerate(projected) if ok))
        elif projected and boxes:
            ious = pair_iou([x[0] for x in projected], boxes)
            prior = np.array([t["last"] for t in self.tracks])
            appearance = np.abs(prior[:, None] - desc[None]).mean(-1)
            scores = ious - 0.004 * appearance
            used = set()
            for k in np.argsort(-scores.ravel(), kind="stable"):
                i, j = map(int, divmod(k, len(boxes)))
                if scores[i, j] < 0.32:
                    break
                if j not in links and i not in used:
                    links[j] = i
                    used.add(i)
        outputs = []
        current = []
        vectors = {}
        if key and self.tower and boxes:
            f, tr, _ = self.tower.forward(im)
            visual = region(f, "L8" if "L8" in f else "Slots", boxes, tr)
            semantic = region(f, "LM", boxes, tr)
            groups = clusters(visual)
        for j, box in enumerate(boxes):
            xy = center(box)
            prior = self.tracks[links[j]] if j in links else None
            if prior is None:
                self.counter += 1
                ident = self.counter
                velocity = None
                events.append(dict(kind="candidate_seen", id=ident))
            else:
                ident = prior["id"]
                velocity = np.round((np.array(xy) - prior["position"]) * 1000 / (ms - self.ms), 2).tolist()
                if np.abs(desc[j] - prior["last"]).mean() > 16:
                    events.append(dict(kind="appearance_changed", id=ident))
            feat_seq = cluster = hypothesis = None
            if key and self.tower:
                vectors[ident] = (visual[j], semantic[j])
                feat_seq, cluster = seq, groups[j]
                if self.menu:
                    names, z = self.menu
                    s = z @ semantic[j]
                    order = np.argsort(-s)
                    gap = float(s[order[0]] - s[order[1]])
                    hypothesis = dict(top=names[order[0]], gap=round(gap, 4), defer=gap < 0.03)
            elif (
                prior
                and ident in self.vectors
                and ms - prior["feature_ms"] <= 500
                and np.abs(desc[j] - prior["anchor"]).mean() < 12
            ):
                vectors[ident] = self.vectors[ident]
                feat_seq, cluster, hypothesis = prior["feature_seq"], prior["cluster"], prior["candidate"]
            row = dict(
                id=ident,
                type="unknown",
                role="unknown",
                position=xy,
                bounds=box,
                velocity=velocity,
                visible=True,
                source=versions[j],
                cluster=cluster,
                feature_seq=feat_seq,
                candidate=hypothesis,
            )
            if refresh:
                row["polygon"] = detected[j]["polygon"]
            outputs.append(row)
            fresh = feat_seq == seq or feat_seq is None
            current.append(
                dict(
                    row,
                    last=desc[j],
                    anchor=desc[j] if fresh else prior["anchor"],
                    feature_ms=ms if fresh else prior["feature_ms"],
                )
            )
        for i, prior in enumerate(self.tracks):
            if i not in links.values():
                events.append(dict(kind="track_lost", id=prior["id"]))
        self.tracks = current
        self.vectors = vectors
        self.prev = small
        self.shape = im.shape
        self.seq, self.ms = seq, ms
        return dict(
            schema="spatial/1",
            stream=self.name,
            seq=seq,
            epoch=self.epoch,
            ms=ms,
            expires_ms=ms + 150,
            reset=reset,
            refreshed=refresh,
            vision_passes=int(bool(key and self.tower and boxes)),
            dominant_translation_px=None if scene is None else np.round(scene * scale, 2).tolist(),
            objects=outputs,
            events=events,
            relations=relation_rows(outputs),
        )
