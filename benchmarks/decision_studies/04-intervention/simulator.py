"""Evaluator only. Resettable, pure branches. No real inputs or outside data."""
from dataclasses import dataclass
from itertools import product
from time import perf_counter_ns

from online import Frame, Policy, Receipt, attribution

DEV = ("normal", "auto")
HELD = ("reverse", "lag", "overwrite", "handoff", "late_auto", "echo")
BLIND = ("queued", "frozen")
MENU = (-1, 0, 1)
SLOT = 300


@dataclass(frozen=True)
class Case:
    kind: str
    offset: int
    d: int
    gap: int
    mechanism: str

    @property
    def start(self):
        return self.offset if self.d == 1 else 14 - self.offset

    @property
    def goal(self):
        return self.start + self.d * self.gap

    @property
    def key(self):
        return f"{self.kind}/{self.offset}/{self.d}/{self.gap}/{self.mechanism}"


def cases(names):
    for values in product(("slider", "list"), (3, 4), (1, -1), (5, 6, 7), names):
        yield Case(*values)


def distance(c, x, y):
    gap = abs(x - y)
    return min(gap, 15 - gap) if c.kind == "list" else gap


def movement(x, y):
    return (y - x + 7) % 15 - 7


def render(c, x, capture):
    """Anonymous grayscale pixels. Orientation, margin, scale and polarity vary."""
    pad, pitch = c.offset + c.gap, 8 if c.offset == 3 else 12
    width = pad * 2 + 14 * pitch + 1
    bg = (32 + 13 * c.gap) if c.d < 0 else (231 - 5 * c.gap)
    ink = 255 - bg
    rows = [bytearray([bg]) * width for _ in range(11 + c.offset)]
    line = 2 if c.gap % 2 else 10
    for i in range(15):
        rows[line][pad + pitch * i] = ink
    p = pad + round(pitch * x)
    for i in range(5, 8):
        rows[i][p-1:p+2] = bytes([ink]) * 3
    if c.kind == "list":
        rows = zip(*rows, strict=True)
    return Frame(tuple(map(bytes, rows)), capture, capture + 10, capture + 240)


@dataclass(frozen=True)
class Outcome:
    end: int
    frames: tuple[Frame, ...]
    queued: int = 0


def advance(c, x, change):
    return (x + change) % 15 if c.kind == "list" else min(14, max(0, x + change))


def branches(c, x, t):
    """Same x, clock and shock tape for all three actions. Never given to policy."""
    m = c.mechanism
    if m not in DEV + HELD + BLIND:
        raise ValueError(m)
    external = None
    if m in ("auto", "late_auto", "echo"):
        external = (-c.d if t == 0 and m == "echo" else c.d) if x != c.goal else 0
    elif m == "overwrite" and t == 2:
        external = -c.d
    elif m == "handoff" and 2 <= t < 5:
        external = (c.d, 0, c.d)[t-2]
    elif m in BLIND and t >= 0:
        external = 0
    inverse = (m == "reverse" and t >= 2) or (m == "handoff" and t >= 5)
    late = m in ("lag", "late_auto") and t >= 2
    result = {}
    for a in MENU:
        delta = (-a if inverse else a) if external is None else external
        y = advance(c, x, delta)
        # Slider travels with eased velocity until detent capture. List jumps.
        elapsed = 80 - (185 if late else 20)
        if c.kind == "slider":
            u = min(1, max(0, elapsed / (60 if late else 120)))
            early = x + (y - x) * (3*u*u - 2*u*u*u)
        else:
            early = x if elapsed < 0 else y
        frames = tuple(render(c, q, SLOT*t + ms) for ms, q in ((80, early), (260, y), (280, y)))
        result[a] = Outcome(y, frames, a if m == "queued" and t >= 0 else 0)
    return result


def after_deadline(c, actions):
    """Flush queued inputs, in order, 12 full intervals after each send."""
    x = c.start
    queue = []
    for t, a in enumerate(actions):
        o = branches(c, x, t)[a]
        x = o.end
        queue.append(o.queued)
    for delta in queue:
        x = advance(c, x, delta)
    return x


def prefix(c):
    frames = [render(c, c.start - 2*c.d, -620)]
    for i in (-2, -1):
        outcome = branches(c, c.start + i*c.d, i)[c.d]
        frames.append((Receipt(c.d, SLOT*i, SLOT*i + 5), outcome.frames))
    return tuple(frames)


def truth(x, ends):
    minus, hold, plus = ends
    if minus == hold == plus:
        return "drift" if hold != x else "?"
    if hold == x:
        return "+" if movement(minus, plus) > 0 else "-"
    raise AssertionError("out of family")


def run(c, group, *, replay=False, timings=None):
    p = Policy(group, c.goal, c.kind == "list")
    view, *history = prefix(c)
    for receipt, frames in history:
        p.choose(view, receipt.issued, forced=receipt.action)
        item = p.observe(receipt, frames, receipt.issued + SLOT, prefix=True)
        assert item and item.delta == c.d
        view = frames[-1]
    x, rows = c.start, []
    for t in range(4 if replay else 12):
        now = t * SLOT
        # Replay forces only the common history, never a candidate's branch result.
        forced = (c.d, -c.d, c.d)[t] if replay and t < 3 else None
        begin = perf_counter_ns()
        decision = p.choose(view, now, forced=forced)
        issued = perf_counter_ns()
        a = decision.action
        receipt = Receipt(a, now, now + (5 if a else 0))
        chosen = branches(c, x, t)
        observation = chosen[a]
        begin_read = perf_counter_ns()
        r = p.observe(receipt, observation.frames, now + SLOT)
        claim = attribution(p.history)
        end_read = perf_counter_ns()
        if timings is not None:
            timings.append((group, issued - begin, end_read - begin_read))
        ends = [chosen[b].end for b in MENU]
        actual = truth(x, ends)
        y = observation.end
        distances = [distance(c, q, c.goal) for q in ends]
        gain = distance(c, x, c.goal) - distances[a+1]
        better = distances[1] - distances[a+1]
        assert r is not None and r.delta == movement(x, y)
        done = x == y == c.goal and a == 0
        rows.append(dict(
            turn=t+1, before=x, action=a, probe=decision.probe, support=decision.support,
            forecast=decision.forecast, hypotheses=decision.hypotheses,
            after=y, visible=r.state, mismatch=decision.forecast != r.state,
            claim=claim, truth=actual, ends=ends, gain=gain, vs_wait=better,
            regret=distances[a+1] - min(distances), done=done,
            # Source, clock and scope for observation / hypothesis / receipt / validation.
            trace=dict(object="one-visible-scale", observation=[view.capture, view.ready, view.expires],
                       prediction=[now, now+SLOT], basis=decision.reason,
                       receipt=["sent" if a else "wait", now, receipt.ready],
                       readback=[[v.capture, v.ready, v.expires] for v in observation.frames],
                       verified=now+SLOT, unknown="insufficient_contrast" if claim == "?" else None)))
        if done:
            break
        x, view = y, observation.frames[-1]
    return rows


def fixed(c, group):
    return run(c, group, replay=True)[-1]
