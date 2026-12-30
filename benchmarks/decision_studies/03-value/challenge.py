"""One falsification pass. Keep the initial measurement immutable and use fresh worlds."""
from contextlib import contextmanager
from dataclasses import replace
from hashlib import sha256
from random import Random
from unittest.mock import patch
import argparse

import study
import value
from develop import HERE, WORK, write_json
from scenes import HOLD, World, render
from study import analyze, load, settings
from value import CURRENT, DEADLINE, STEP, Frame, schedule

FRESH = WORK/"challenge"
LOCK2 = HERE/"challenge-lock.json"
WIDE = replace(settings()[0], fast=64)
FIRST2 = 256


def three_band(arm, cfg, now, views, used, shadow=False):
    if len(views) >= 2:
        p, v = views[-2:]
        if (p.gap is not None and v.gap is not None and v.capture-p.capture == STEP
                and v.gap-p.gap >= 32):
            cfg = WIDE
    return schedule(arm, cfg, now, views, used, shadow)


def new_world(kind, i):
    rng = Random(200000 + 1000*HOLD.index(kind) + i)
    rep, ph = divmod(i, 4)
    onset = rng.randrange(4, 23)*STEP + ph*10 + rng.randrange(10)
    axis = rng.choice(("W", "S", "N", "E"))
    origin = rng.choice((225, 395, 590, 780))+rng.randrange(21)
    width = rng.choice((16, 22, 30))
    sign = 1 if axis in ("E", "S") else -1
    glyph = (1,) + tuple(rng.randrange(2) for _ in range(15))
    twin = glyph[:-2] + (1-glyph[-2], glyph[-1])
    other = glyph[:2]+(1-glyph[2],)+glyph[3:]
    speed = rng.uniform(0.14, 0.68)
    if kind == "fast":
        speed = rng.uniform(0.80, 1.60)
    if kind == "lag":
        speed = rng.uniform(0.24, 0.96)
    # One new speed discontinuity. Equal acceleration/deceleration within each phase.
    change = rng.randint(35, 145)
    ratio = (0.5, 1.5)[(rep//2) % 2]
    turn = rng.choice((-4, -2, 1, 4, 9))
    switch = kind == "switch" and rep % 2 == 1
    def offset(dt):
        travel = speed * (dt + (ratio-1)*min(dt+change, 0))
        if kind == "empty":
            travel = min(travel, -1)
        elif kind == "turn":
            travel = turn - abs(travel-speed*max(0, int(turn/speed)))
        elif kind == "ramp" and dt > -100:
            # Further continuous acceleration through the gate.
            travel *= 1 + 0.45*min(1, dt/100)*(1+min(dt, 0)/100)
        return int(travel // 1)
    positions = [offset(t-onset) for t in range(DEADLINE)]
    truth = tuple(t for t, d in enumerate(positions) if 0 <= d <= width
                  and not (switch and t >= onset-45))
    frames = []
    for t in range(0, DEADLINE, STEP):
        dt = t-onset
        if kind == "lag" and t < 880 and t != 480 and rng.random() < 0.30:
            continue
        hidden = kind == "veil" and (rep % 8 == 0 or -85 <= dt < (rep % 4)*25-20)
        sprite = twin if switch and dt >= -45 else glyph
        marks = [] if hidden else [(origin+sign*positions[t], sprite)]
        if kind in ("crowd", "empty"):
            marks.append((origin+sign*(width-round(dt*0.42)), twin if rep % 2 else other))
        cheap, fine = rng.randint(5, 18), rng.randint(17, 34)
        if kind == "lag":
            if rng.random() < 0.55:
                cheap += rng.randint(24, 110)
            if rng.random() < 0.55:
                fine += rng.randint(50, 146)
        frames.append(Frame(t, t+cheap, t+fine, render(axis, origin, width, marks)))
    return World(f"{kind}-{i:03}", ph, glyph, tuple(frames), truth, axis, origin, width)


def new_worlds():
    for i in range(FIRST2, FIRST2+study.COUNT):
        for m in HOLD:
            yield new_world(m, i)


@contextmanager
def experiment():
    # Test-only injection in this interpreter. Unmodified first-pass queue, clocks, scores and CPU.
    with (patch.object(value, "schedule", three_band), patch.object(study, "worlds", new_worlds),
          patch.object(study, "WORK", FRESH)):
        yield


def contract():
    return dict(sha256={f: sha256((HERE/f).read_bytes()).hexdigest()
                        for f in ("frozen.json", "CHALLENGE.md", "challenge.py")},
                first=FIRST2, count_each=study.COUNT, high_change_px=32, radius_px=64)


def lock():
    cfg, _ = settings()
    with patch.object(value, "schedule", three_band):
        counts = study.summarize(CURRENT, "first_as_development", [
            study.score(w, study.execute(w, CURRENT, cfg)) for w in study.worlds()])
    record = dict(**contract(), development=counts)
    if LOCK2.exists():
        assert load(LOCK2) == record
    else:
        write_json(LOCK2, record)
    print(record)


def check():
    data = load(LOCK2)
    for k, v in contract().items():
        assert data[k] == v


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    group = parser.add_mutually_exclusive_group(required=True)
    for flag in ("lock", "measure", "replay"):
        group.add_argument("--"+flag, action="store_true")
    args = parser.parse_args()
    if args.lock:
        lock()
    else:
        check()
        with experiment():
            if args.measure:
                study.measure()
            if args.replay:
                r, o = study.replay()
                assert r == study.read_rows() and o == load(FRESH/"oracle.json")
                print("Replayed new terrain, all decisions and separate ceiling.")
            result = analyze(study.read_rows(), load(FRESH/"timing.json"), load(FRESH/"oracle.json"))
            write_json(FRESH/"analysis.json", result)
            print(result["verdict"], result["paired"][CURRENT], result["oracle_only"])
