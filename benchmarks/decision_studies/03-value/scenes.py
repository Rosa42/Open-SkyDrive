"""Private resettable evaluator. All coordinates, identities and event ticks stay here."""
from dataclasses import dataclass
from random import Random

from value import DEADLINE, LIFETIME, SEND, STEP, Frame, Raster

DEV = ("linear", "pause")
HOLD = ("ramp", "fast", "turn", "veil", "crowd", "switch", "lag", "empty")
SIZE = 1024


@dataclass(frozen=True)
class World:
    name: str
    phase: int
    key: tuple
    frames: tuple
    truth: tuple
    axis: str
    band: int
    width: int


def render(axis, band, width, sprites):
    # One rectified instrument crop. Row 0 is a fiducial, rows 1..15 a variable glyph.
    end = band + width * (1 if axis in ("E", "S") else -1)
    strip = bytearray(SIZE)
    start = min(band, end)
    strip[start:start+width+1] = bytes([1])*(width+1)
    rows = [bytearray(SIZE) for _ in range(16)]
    for x, glyph in sprites:
        if 0 <= x < SIZE:
            for row, bit in zip(rows, glyph, strict=True):
                row[x] = bit
    return Raster(axis, bytes(strip), tuple(map(bytes, rows)))


def build(kind, index):
    dev = kind in DEV
    rng = Random(73000 + (DEV+HOLD).index(kind)*1000 + index)
    phase = index % 4
    rep = index // 4
    crossing = rng.randrange(4, 23)*40 + phase*10 + rng.randrange(10)
    axis = "E" if dev else rng.choice(("N", "S", "W"))
    origin = rng.randrange(440, 560) if dev else rng.choice((310, 370, 670, 720))+rng.randrange(23)
    sign = 1 if axis in ("E", "S") else -1
    width = rng.choice((20, 28) if dev else (14, 24, 34))
    glyph = (1,) + tuple(rng.randrange(2) for _ in range(15))
    similar = glyph[:-1]+(1-glyph[-1],)
    other = (1, 1-glyph[1])+glyph[2:]
    speed = rng.uniform(0.14, 0.68) if kind != "fast" else rng.uniform(0.80, 1.6)
    if kind == "lag":
        speed = rng.uniform(0.24, 0.96)
    inactive = kind == "empty" or (dev and rep % 5 == 4)
    switch = kind == "switch" and rep % 2 == 1
    turn_at = rng.choice((-3, -1, 2, 6, 12))
    # No target state is ever encoded as a score, color label or hidden ID on the wire.
    def offset(dt):
        if inactive:
            pos = min(-2, speed*dt)
        elif kind == "turn":
            # For a shallow entry the first in-band millisecond defines the phase.
            pos = turn_at - abs(speed*(dt-max(0, int(turn_at/speed))))
        elif kind == "ramp":
            pos = speed*dt*(1+0.6*max(-1, min(1, dt/160)))
        elif kind == "pause":
            pos = speed*(dt if dt >= -50 else max(-50, dt+100))
        elif kind in ("veil", "crowd", "switch", "lag"):
            pos = speed*max(dt, 0.6*dt-28)
        else:
            pos = speed*dt
        return int(pos // 1)

    positions = [offset(t-crossing) for t in range(DEADLINE)]
    truth = tuple(t for t, d in enumerate(positions)
                  if 0 <= d <= width and not (switch and t >= crossing-60))
    frames = []
    for t in range(0, DEADLINE, STEP):
        dt = t-crossing
        # Base slot and final quota slots are clock-guaranteed for every policy.
        if kind == "lag" and t != 480 and t < 880 and rng.random() < 0.30:
            continue
        d = positions[t]
        hide = kind == "veil" and (rep % 8 == 0 or -60 <= dt < (rep % 4)*30-30)
        main = similar if switch and dt >= -60 else glyph
        sprites = [] if hide else [(origin+sign*d, main)]
        if kind in ("crowd", "empty"):
            decoy = similar if rep % 2 else other
            x = origin+sign*(width-round(0.54*dt))
            sprites.append((x, decoy))
        cheap = rng.randint(5, 18)
        fine = rng.randint(17, 34)
        if kind == "lag":
            if rng.random() < 0.55:
                cheap += rng.randint(24, 110)
            if rng.random() < 0.55:
                fine += rng.randint(50, 146)
        frames.append(Frame(t, t+cheap, t+fine, render(axis, origin, width, sprites)))
    return World(f"{kind}-{index:03}", phase, glyph, tuple(frames), truth, axis, origin, width)


def score(world, trace):
    truth = world.truth
    event = bool(truth)
    late = sum(r.state == "in" and r.available+SEND > min(r.capture+LIFETIME, DEADLINE)
               for r in trace.reviews)
    usable = [r for r in trace.reviews if r.state != "unknown" and
              r.available+SEND <= min(r.capture+LIFETIME, DEADLINE)]
    correct = bool(trace.send and trace.send[0] in truth and trace.send[1] <= DEADLINE)
    error = bool(trace.send and not correct)
    if trace.send:
        outcome = "correct" if correct else "wrong"
    elif late:
        outcome = "timeout"
    elif not usable:
        outcome = "unknown"
    else:
        outcome = "abstain"
    tracked = any(v.gap is not None and p.gap is not None and v.capture-p.capture == STEP
                  for p, v in zip(trace.views, trace.views[1:]))
    return dict(scene=world.name, mechanism=world.name.split("-")[0], phase=world.phase,
                event=event, outcome=outcome, miss=event and not correct, error=error,
                latency=trace.send[1]-truth[0] if correct else None, late=bool(late),
                checks=len(trace.reviews), visible=sum(v.gap is not None for v in trace.views),
                forecasts=sum(a.window is not None for _, _, a, _ in trace.advice),
                tracked=tracked, unknown_reads=sum(r.state == "unknown" for r in trace.reviews),
                stale_reads=sum(r.available+SEND > min(DEADLINE, r.capture+LIFETIME)
                                for r in trace.reviews),
                fallback=sum(a.window is None for _, _, a, _ in trace.advice),
                polls=len(trace.advice), frame_count=len(world.frames),
                receipt=trace.receipt, readback=trace.readback,
                post_send=sum(bool(trace.send and r.capture > trace.send[1]) for r in trace.reviews),
                unverified=not usable, orders=len(trace.orders),
                forced=sum(o.reason == "reserve" for o in trace.orders),
                no_grid_hit=event and not any(f.capture in truth for f in world.frames),
                delivery=[r.available-r.capture for r in trace.reviews],
                inspected=[r.capture for r in trace.reviews], send=trace.send,
                start=truth[0] if truth else None, end=truth[-1] if truth else None)
