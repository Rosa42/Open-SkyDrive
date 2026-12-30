"""Offline integration check using actual capture gating. No desktop access."""

from __future__ import annotations

import json
from types import SimpleNamespace

from PIL import Image, ImageDraw

from freefall.capture.capturer import Capturer
from freefall.capture.ring import FrameRing
from freefall.config import Config
from freefall.perception.decision_memory import DecisionMemory
from freefall.perception.semantic import SemanticStream


class Synthetic:
    name = "synthetic"

    def __init__(self):
        self.index = 0
        self.fps = Config().fps

    def now(self):
        return 1 + self.index / self.fps

    def grab(self, *_):
        image = Image.new("RGB", (384, 216), "white")
        draw = ImageDraw.Draw(image)
        x = 12 + min(self.index, 5) * 32
        draw.rectangle((x, 48, x + 60, 96), fill="black")
        return image


def run(**kwargs):
    source = Synthetic()
    ring = FrameRing()
    capture = Capturer(backend=source, display=0, clock=source, ring=ring, fps=source.fps)
    stream = SemanticStream("window", **kwargs)
    speech = SimpleNamespace(ready=True, revision=0, discontinuities=0)
    memory = DecisionMemory(None, clock=lambda: 1000 * source.now())
    result = []
    try:
        for i in range(15):
            source.index = i
            frame = capture.capture_once()
            if frame is None:
                continue
            event = stream.from_frame(ring.newest())
            memory.advance(event, speech)
            # A single seeded observation isolates continuity from visual recognition.
            if not result:
                assert memory.observe("control", 1, "c1", "present")
            result.append(
                {
                    "seq": frame.seq,
                    "t": frame.t,
                    "reset": event["reset"],
                    "prior": bool(memory.recall("control", 1, "c1")),
                    "current_at_150": stream.change.current(event, event["ms"] + 150),
                    "current_at_151": stream.change.current(event, event["ms"] + 151),
                }
            )
    finally:
        memory.close()
    return result


def verify():
    default = run()
    probe = run(max_gap_ms=375)
    for rows in (default, probe):
        assert [r["seq"] for r in rows] == list(range(1, 8))
        assert [r["t"] for r in rows] == [1, 1.25, 1.5, 1.75, 2, 2.25, 4.25]
        assert rows[0]["reset"] == "initial"
        assert rows[-1]["reset"] == "time_gap" and not rows[-1]["prior"]
        assert not any(r["current_at_151"] for r in rows)
    assert all(r["reset"] == "time_gap" and not r["prior"] for r in default[1:6])
    assert all(r["reset"] is None and r["prior"] and r["current_at_150"] for r in probe[1:6])
    return {"default": default, "probe": probe}


if __name__ == "__main__":
    print(json.dumps(verify(), indent=2))
