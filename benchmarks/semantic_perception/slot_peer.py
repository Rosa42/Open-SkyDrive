"""Cross-check small references against directly identified peers in one observation history."""

from __future__ import annotations

from collections import defaultdict

import cv2 as cv
import numpy as np


_SIZE = 56
_INSET = _SIZE // 5
_MAX_PAIRS = 160
_MAX_TARGETS = 24


def _patch(image, rect):
    x, y, r, b = rect
    if not (0 <= x < r <= image.shape[1] and 0 <= y < b <= image.shape[0]) or min(r - x, b - y) < 12:
        return None
    patch = cv.resize(image[y:b, x:r], (_SIZE, _SIZE))
    center = patch[_INSET:-_INSET, _INSET:-_INSET]
    if patch.shape != (_SIZE, _SIZE, 3) or patch.dtype != np.uint8 or cv.cvtColor(center, cv.COLOR_BGR2GRAY).std() < 6:
        return None
    # Immutable normalized bytes can be shared with a private worker copy.
    return patch.tobytes()


def capture(image, box):
    data = _patch(image, box)
    return (tuple(box), data) if data else None


def _planes(image):
    gray = cv.cvtColor(image, cv.COLOR_BGR2GRAY)
    dx, dy = (cv.Sobel(gray, cv.CV_32F, x, y) for x, y in ((1, 0), (0, 1)))
    return np.concatenate((image.transpose(2, 0, 1), dx[None], dy[None]), axis=0)


def _unit(patches, depth):
    flat = np.ascontiguousarray(patches).reshape(-1, depth, patches.shape[-1] ** 2)
    flat -= flat.mean(axis=2, keepdims=True)
    flat = flat.reshape(len(flat), -1)
    norm = np.sqrt(np.einsum("ij,ij->i", flat, flat))
    flat /= np.maximum(norm, 1e-6)[:, None]
    return flat


def _decode(data):
    return np.frombuffer(data, dtype=np.uint8).reshape(_SIZE, _SIZE, 3)


def _compare(queries, targets):
    """Batch all references against each candidate, one bounded search region at a time."""
    center = np.stack([_planes(_decode(data))[:, _INSET:-_INSET:2, _INSET:-_INSET:2] for data in queries])
    appearance, shape = _unit(center[:, :3], 3), _unit(center[:, 3:], 2)
    support = _SIZE - 2 * _INSET
    results = []
    for data in targets:
        regions = []
        for scale in (0.9, 1.0, 1.1):
            pixels = _planes(cv.resize(_decode(data), None, fx=scale, fy=scale))
            trim = (pixels.shape[-1] - support) // 2 - 3
            windows = np.lib.stride_tricks.sliding_window_view(
                pixels[:, trim:-trim, trim:-trim], (support, support), axis=(1, 2)
            )
            regions.append(windows.transpose(1, 2, 0, 3, 4)[:, :, :, ::2, ::2])
        regions = np.stack(regions)
        color = np.einsum("ij,kj->ik", appearance, _unit(regions[:, :, :, :3], 3))
        edges = np.einsum("ij,kj->ik", shape, _unit(regions[:, :, :, 3:], 2))
        # Require a common registration for both cues, and keep the separate
        # maxima to veto a competing member with either cue.
        alignment = np.minimum(color / 0.60, edges / 0.30).argmax(axis=1)
        index = np.arange(len(queries)), alignment
        results.append(np.column_stack((color[index], edges[index], color.max(axis=1), edges.max(axis=1))))
    return np.stack(results, axis=1)


def _winner(scores):
    scores = np.asarray(scores)
    if not np.isfinite(scores).all():
        return None
    best = scores.argmax(axis=0)
    if not (best == best[0]).all():
        return None
    top = scores[best[0]]
    second = np.partition(scores, -2, axis=0)[-2]
    if top[0] < 0.60 or top[1] < 0.30 or np.min(top - second) < 0.10:
        return None
    return int(best[0])


def verify(rows, sample, members, result, direct):
    """Return temporary reference aliases, never new witnesses or subject identities."""
    if result.get("status") != "observed" or len(members) < 2:
        return {}
    lookup = {r["source"]["id"]: r for r in result["matches"]}
    if len(lookup) != len(result["matches"]):
        return {}
    anchors, weak = defaultdict(list), {}
    for row in rows:
        if not row.peer:
            continue
        ref = row.content["relation"]["other"]
        match = lookup.get(ref)
        if not match or row.content["uid"] not in direct:
            return {}
        src = match["source"]
        box, data = row.peer
        if (
            src["epoch"] != sample.epoch
            or src["seq"] != row.sequence
            or src["ms"] != row.ms
            or tuple(src["box"]) != box
            or row.sequence >= sample.seq
            or row.ms >= sample.ms
        ):
            return {}
        subject = direct[row.content["uid"]]
        if ref in direct and direct[ref] != subject:
            anchors[data].append((row.sequence, direct[ref]))
        elif match["status"] == "weak" and match["box"] is None and match["margin"] > 0:
            weak[ref] = (data, subject, row.sequence)
        else:
            return {}
    if not weak or len({label for group in anchors.values() for _, label in group}) < 2:
        return {}
    unique = list(dict.fromkeys(data for data, _, _ in weak.values()))
    count = len(anchors) + len(members)
    if count > _MAX_TARGETS or len(unique) * count > _MAX_PAIRS:
        return {}
    gallery = [_patch(sample.image, box) for box in members]
    if not all(gallery):
        return {}

    scores = dict(zip(unique, _compare(unique, [*gallery, *anchors])))

    verified = {}
    for ref, (data, subject, seq) in weak.items():
        winner = _winner(scores[data][:len(gallery)])
        if winner is None or winner == subject:
            continue
        support = set()
        for (a, g, best_a, best_g), witnesses in zip(scores[data][len(gallery):], anchors.values()):
            if any(label != winner for _, label in witnesses) and min(best_a, best_g) >= 0.80:
                break  # Conflicting direct evidence overrides any number of agreements.
            if min(a, g) >= 0.90:
                support.update(q for q, label in witnesses if q != seq and label == winner)
        else:
            if len(support) >= 2:
                verified[ref] = winner
    return verified
