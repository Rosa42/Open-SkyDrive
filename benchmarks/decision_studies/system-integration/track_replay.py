"""Compare a continuous sequence of redacted, lossless observations. No actions or model."""

from __future__ import annotations

import argparse
from collections import Counter, deque
from hashlib import sha256
import json
from math import isfinite
from pathlib import Path
import re

import cv2 as cv
import numpy as np

from freefall.perception.regions_fast import discover
from freefall.perception.still_guard import StationaryReference

_EVENT = re.compile(rb'^\s*\{\s*(?:"t"\s*:\s*[\d.]+,\s*)?"event"\s*:\s*"([^"]+)"')
_FIELDS = ("target", "box", "relation", "tracks", "moving", "reason", "confidence", "stable_ms", "armed")


def _require(condition, issue):
    if not condition:
        raise ValueError(issue)


def _inputs(folder):
    raw = (folder.parent / "manifest.json").read_bytes()
    manifest = json.loads(raw)
    interval = manifest.get("snapshot_interval")
    _require(manifest.get("snapshot_format") == "png" and type(interval) is int and interval == 1, "not lossless")
    selected = ended = False
    frames, observations = [], {}
    with (folder / "trace.jsonl").open("rb") as stream:
        for line in stream:
            match = _EVENT.match(line)
            _require(match and not ended, "invalid event order")
            event = match[1]
            if event == b"end":
                ended = True  # No need to parse any outcome.
                continue
            if event not in (b"selection", b"frame", b"reference_track"):
                continue
            row = json.loads(line)
            if event == b"selection":
                _require(not selected and row.get("manifest_sha256") == sha256(raw).hexdigest(), "manifest mismatch")
                selected = True
                continue
            seq = row.get("seq")
            _require(selected and type(seq) is int and seq == len(frames), "missing or reordered sample")
            if event == b"reference_track":
                _require(seq not in observations and "cue" in row, "invalid reference")
                _require(row["cue"] is None or isinstance(row["cue"], str) and row["cue"], "invalid cue")
                observations[seq] = row
                continue
            ms, epoch = row.get("ms"), row.get("epoch")
            _require(
                type(ms) in (float, int) and isfinite(ms) and ms >= 0 and (not frames or ms > frames[-1][0]),
                "invalid capture clock",
            )
            _require(type(epoch) is int and epoch > 0, "invalid epoch")
            frames.append((ms, epoch, row.get("bgr_sha256")))
    _require(ended and frames and observations and max(observations) < len(frames), "incomplete trace")
    expected = {f"capture-{i:05d}.png" for i in range(len(frames))}
    _require({p.name for p in folder.glob("capture-*")} == expected, "capture inventory mismatch")
    return frames, observations


def _load(path, digest):
    _require(path.is_file() and not path.is_symlink(), "missing local frame")
    data = path.read_bytes()
    _require(data.startswith(b"\x89PNG\r\n\x1a\n") and data[24:26] == b"\x08\x02", "expected 8-bit RGB PNG")
    image = cv.imdecode(np.frombuffer(data, np.uint8), cv.IMREAD_UNCHANGED)
    _require(image is not None and sha256(image).hexdigest() == digest, "pixel digest mismatch")
    return image


def _state(tracker, seq, ms, packet):
    sides, still = tracker._sides, tracker._still
    row = dict(
        seq=seq,
        reason=packet["reason"],
        movers=sum(m.status == "moved" for m in tracker._members),
        isolated=tracker._isolated,
        still="none",
    )
    if tracker._merged is not None:
        row["merged_ms"] = round(ms - tracker._merged, 1)
    if sides:
        row["sides"] = dict(
            samples=sides.samples, near=bool(sides.near), crossed=bool(sides.crossed), invalid=bool(sides.invalid)
        )
        if sides.seen_ms is not None:
            row["sides"]["age_ms"] = round(ms - sides.seen_ms, 1)
        if sides.ids and packet["relation"]:
            row["sides"]["in_pair"] = packet["relation"]["id"] in sides.ids
    if still:
        row["still"] = "merged" if still.merge is not None else "approach" if still.pair else "anchor"
        row["settling"] = bool(still.settling)
    return row


def replay(folder):
    folder = Path(folder)
    frames, observations = _inputs(folder)
    tracker = StationaryReference()
    previous_shape = last = seen = None
    cue = armed = False
    errors, losses = Counter(), Counter()
    differences, windows = [], []
    history = deque(maxlen=5)
    continued = 0
    for seq, (ms, epoch, digest) in enumerate(frames):
        image = _load(folder / f"capture-{seq:05d}.png", digest)
        reset = not seq or image.shape != previous_shape or ms - frames[seq - 1][0] > tracker.max_gap
        _require(epoch == (frames[seq - 1][1] if seq else 0) + int(reset), "inconsistent epoch")
        previous_shape = image.shape
        expected = observations.get(seq)
        prompt = bool(expected["cue"]) if expected else cue
        falling = cue and not prompt
        prior = tracker._relation
        sides, still = tracker._sides, tracker._still
        if reset or falling:
            tracker.end_selection()
            armed = False
        cue = prompt
        regions = [{"box": list(obj["box"])} for obj in discover(image, limit=32)]
        packet = tracker.update(image, ms, epoch, seq, regions)
        relation = packet["relation"]
        token = (epoch, relation["seq"], relation["id"]) if relation else None
        if token != seen:
            armed = False
        seen = token
        if token and packet["moving"] and not cue and relation["seq"] < seq:
            armed = True
        packet["armed"] = armed
        continued += int(packet.get("stationary_reobserved", False))
        signature = (token, packet["reason"], cue, packet["moving"], len(packet["tracks"]))
        emits = signature != last or bool(token and packet["moving"])
        last = signature
        diff = []
        if expected is not None:
            # Python equality alone accepts a boolean in place of a numeric track ID.
            diff = [
                k
                for k in _FIELDS
                if k not in expected or json.dumps(packet[k], sort_keys=True) != json.dumps(expected[k], sort_keys=True)
            ]
            if expected.get("stationary_reobserved", False) is not packet.get("stationary_reobserved", False):
                diff.append("stationary_reobserved")
            if not emits:
                diff.append("extra_row")
        elif emits:
            diff.append("missing_row")
        if diff:
            errors.update(diff)
            if len(differences) < 16:
                differences.append(seq)
        state = _state(tracker, seq, ms, packet)
        if still and still.closed:
            state["witness_closed"] = True
        if windows and windows[-1]["seq"] == seq - 1:
            windows[-1]["after"] = state
        if prior and not relation:
            kind = "epoch" if reset else "cue_end" if falling else "interrupted"
            if losses[kind] < 3:
                windows.append(
                    dict(
                        kind=kind,
                        seq=seq,
                        before=list(history),
                        at=state,
                        expired=ms - prior["ms"] >= tracker.ttl,
                        empty=not regions,
                        side_invalid=bool(sides and sides.invalid),
                        witness_closed=bool(still and still.closed),
                    )
                )
            losses[kind] += 1
        history.append(state)
    return dict(
        frames=len(frames),
        references=len(observations),
        aligned=not errors,
        differences=dict(errors),
        first_differences=differences,
        stationary_reobserved=continued,
        losses=dict(losses),
        windows=windows,
    )


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("attempt", type=Path)
    cv.setNumThreads(1)
    try:
        report = replay(parser.parse_args().attempt)
    except (ValueError, OSError, TypeError, KeyError, cv.error) as exc:
        parser.error(str(exc) if type(exc) is ValueError else "invalid input")
    print(json.dumps(report, allow_nan=False))
    raise SystemExit(0 if report["aligned"] else 1)
