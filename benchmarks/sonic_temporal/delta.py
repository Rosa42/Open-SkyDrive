"""Offline 3-frame sensor; no desktop handles or action API. BGR uint8 input."""

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path

import cv2 as cv
import numpy as np

BRIDGE_SHA = "87c292b24253a7e50ec94bd0d3d71ac5e78ed41f73008f01000ddff11c794d4d"
PATCH = 16


def load_projection(bridge: Path):
    """Extract the actual Pro pixel projection without Torch or a remote loader."""
    raw = bridge.read_bytes()
    if hashlib.sha256(raw).hexdigest() != BRIDGE_SHA:
        raise ValueError("unexpected Pro bridge")
    start = 8 + int.from_bytes(raw[:8], "little")
    header = json.loads(raw[8:start])
    weight = header["dense.vision_tower.patch_embedder.input_proj.weight"]
    if weight["dtype"] != "BF16" or weight["shape"] != [768, 768]:
        raise ValueError("unexpected projection")
    i, j = weight["data_offsets"]
    bits = np.frombuffer(raw[start + i : start + j], "<u2").astype("<u4")
    return np.ascontiguousarray((bits << 16).view("<f4").reshape(768, 768).T)


@dataclass(frozen=True)
class Sample:
    epoch: str
    seq: int
    ms: float
    pixels: np.ndarray


def patches(bgr):
    h, w = bgr.shape[:2]
    rgb = cv.cvtColor(bgr, cv.COLOR_BGR2RGB)
    rgb = cv.copyMakeBorder(rgb, 0, -h % PATCH, 0, -w % PATCH, cv.BORDER_REPLICATE)
    ph, pw = rgb.shape[0] // PATCH, rgb.shape[1] // PATCH
    tiles = rgb.reshape(ph, PATCH, pw, PATCH, 3).transpose(0, 2, 1, 3, 4)
    return tiles.reshape(ph * pw, 768).astype(np.float32) * np.float32(2 / 255)


def energy(a, b, projection=None, sparse=False):
    # (Wx + p) - (Wy + p) = W(x-y) on the same grid. No transformer layers.
    delta = b - a
    if projection is not None:
        if sparse:
            # Exact only for tiles that haven't changed. No amplitude prefilter.
            active = np.any(delta, axis=1)
            values = delta[active] @ projection
            out = np.zeros(len(delta), np.float32)
            out[active] = np.einsum("ij,ij->i", values, values)
            return np.sqrt(out / 768)
        delta = delta @ projection
    return np.sqrt(np.einsum("ij,ij->i", delta, delta) / 768)


def boxes(mask, h, w):
    _, _, stats, _ = cv.connectedComponentsWithStats(mask.astype("uint8"), connectivity=8)
    regions = []
    for x, y, dx, dy, _area in stats[1:].tolist():
        regions.append([x * PATCH, y * PATCH, min(w, (x + dx) * PATCH), min(h, (y + dy) * PATCH)])
    return regions


def valid(triple, now_ms, threshold, max_gap_ms, max_age_ms):
    if len(triple) != 3 or not np.isfinite([now_ms, threshold, max_age_ms, max_gap_ms]).all():
        return False
    a, b, c = triple
    if (
        not a.epoch
        or threshold < 0
        or not a.epoch == b.epoch == c.epoch
        or len(a.pixels.shape) != 3
        or a.pixels.shape[2] != 3
        or a.pixels.size == 0
        or any(x.pixels.shape != a.pixels.shape or x.pixels.dtype != np.uint8 for x in triple)
        or not 0 <= now_ms - c.ms <= max_age_ms
        or any(y.seq != x.seq + 1 or not 0 < y.ms - x.ms <= max_gap_ms for x, y in [(a, b), (b, c)])
    ):
        return False
    return True


def observe(triple, now_ms, threshold, projection=None, *, sparse=False, max_gap_ms=75, max_age_ms=100):
    """Changed tiles in [left,top,right,bottom) coordinates. Unknown means discard."""
    if not valid(triple, now_ms, threshold, max_gap_ms, max_age_ms):
        return {"kind": "unknown"}
    c = triple[-1]
    h, w = c.pixels.shape[:2]
    grid = ((h + 15) // 16, (w + 15) // 16)
    z = [patches(x.pixels) for x in triple]
    changes = []
    active = []
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        values = energy(z[i], z[j], projection, sparse)
        mask = (values > threshold).reshape(grid)
        # Two tiles are required here. Single-patch events may be lost.
        active.append(int(mask.sum()) >= 2)
        changes.append(
            {
                "from": triple[i].seq,
                "to": triple[j].seq,
                "strength": float(np.partition(values, -2)[-2]) if len(values) > 1 else 0.0,
                "boxes": boxes(mask, h, w) if active[-1] else [],
            }
        )
    return report(c, changes, active)


def report(c, changes, active):
    if active[0] and active[1] and not active[2]:
        kind = "transient"
    elif any(active):
        kind = "change"
    else:
        kind = "below_threshold"
    return {"kind": kind, "epoch": c.epoch, "seq": c.seq, "ms": c.ms, "intervals": changes}


def quick(triple, now_ms, rois=(), *, max_gap_ms=75, max_age_ms=100):
    """Read-only pixel trigger. Optional fixed client rectangles in (x,y,w,h)."""
    if not valid(triple, now_ms, 20, max_gap_ms, max_age_ms):
        return {"kind": "unknown"}
    h, w = triple[-1].pixels.shape[:2]
    regions = rois or [(0, 0, w, h)]
    if any(x < 0 or y < 0 or dx <= 0 or dy <= 0 or x + dx > w or y + dy > h for x, y, dx, dy in regions):
        return {"kind": "unknown"}
    changes = []
    for i, j in [(0, 1), (1, 2), (0, 2)]:
        rectangles = []
        for x, y, dx, dy in regions:
            area = np.s_[y : y + dy, x : x + dx]
            diff = cv.absdiff(triple[i].pixels[area], triple[j].pixels[area])
            mask = cv.bitwise_not(cv.inRange(diff, (0, 0, 0), (20, 20, 20)))
            mask = cv.morphologyEx(mask, cv.MORPH_CLOSE, np.ones((3, 3), np.uint8))
            contours, _ = cv.findContours(mask, cv.RETR_EXTERNAL, cv.CHAIN_APPROX_SIMPLE)
            for contour in contours:
                if cv.contourArea(contour) >= 28:
                    u, v, a, b = cv.boundingRect(contour)
                    rectangles.append([x + u, y + v, x + u + a, y + v + b])
        changes.append({"from": triple[i].seq, "to": triple[j].seq, "boxes": rectangles})
    return report(triple[-1], changes, [bool(d["boxes"]) for d in changes])


def watch(triple, now_ms, rois=()):
    """A passive observation per triple, including a coarse full-view guard.

    Regions are existing anchors. Unexpected large changes outside them request
    re-observation only. A quiet result is not proof that an anchor still exists.
    """
    result = quick(triple, now_ms, rois)
    if result["kind"] == "unknown" or not rois:
        return result
    h, w = triple[0].pixels.shape[:2]
    size = ((w + 7) // 8, (h + 7) // 8)
    small = [cv.resize(f.pixels, size, interpolation=cv.INTER_AREA) for f in triple]
    sx, sy = size[0] / w, size[1] / h
    outside = np.ones((size[1], size[0]), np.uint8)
    for x, y, dx, dy in rois:
        outside[int(y * sy) : int(np.ceil((y + dy) * sy)), int(x * sx) : int(np.ceil((x + dx) * sx))] = 0
    drift = []
    for i, j in [(0, 1), (1, 2)]:
        difference = cv.absdiff(small[i], small[j])
        changed = cv.inRange(difference, (0, 0, 0), (12, 12, 12)) == 0
        _, _, stats, _ = cv.connectedComponentsWithStats(changed.astype(np.uint8) * outside)
        if any(area >= 18 for area in stats[1:, cv.CC_STAT_AREA]):
            drift.append([triple[i].seq, triple[j].seq])
    if drift:
        result.update(kind="reobserve", outside_intervals=drift)
    return result
