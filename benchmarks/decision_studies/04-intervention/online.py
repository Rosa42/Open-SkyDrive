"""No simulator import. All positions and transitions come from delivered rasters."""
from dataclasses import dataclass

GROUPS = {"wait": 0, "repeat": 0, "passive": 0, "direct1": 0, "direct2": 0,
          **{f"{name}{n}": n for name in ("fixed", "memory") for n in (0, 1, 3)}}


@dataclass(frozen=True)
class Frame:
    pixels: tuple[bytes, ...]
    capture: int
    ready: int
    expires: int


@dataclass(frozen=True)
class Receipt:
    action: int  # 0 is a local observation interval, never a device dispatch
    issued: int
    ready: int


@dataclass(frozen=True)
class Reading:
    action: int
    delta: int
    state: tuple[str, str]


@dataclass(frozen=True)
class Plan:
    action: int
    probe: bool
    forecast: tuple[str, str]
    support: str
    reason: str
    hypotheses: tuple[tuple[str, str], ...]


def axis(frame):
    """Public encoding: one uniformly marked scale and a separate square cursor."""
    rows = frame.pixels
    if len(rows) > len(rows[0]):
        rows = tuple(map(bytes, zip(*rows, strict=True)))
    colors = b"".join(rows)
    bg = max(set(colors), key=colors.count)
    ticks, cursor = [], []
    for row in rows:
        n = len(row) - row.count(bg)
        if n == 0:
            continue
        xs = [i for i, color in enumerate(row) if color != bg]
        if n >= 5:
            if ticks:
                raise ValueError("competing scales")
            ticks = xs
        else:
            cursor.append(xs)
    if (len(ticks) < 5 or len(set(b - a for a, b in zip(ticks, ticks[1:]))) != 1
            or len(cursor) != 3 or cursor != [cursor[0]] * 3 or len(cursor[0]) != 3
            or cursor[0][-1] - cursor[0][0] != 2):
        raise ValueError("ambiguous identity")
    value = (cursor[0][1] - ticks[0]) / (ticks[1] - ticks[0])
    if not 0 <= value <= len(ticks) - 1:
        raise ValueError("cursor outside scale")
    return value, (len(frame.pixels), len(frame.pixels[0]), tuple(ticks))


def read(frame):
    return axis(frame)[0]


def sign(x):
    return (x > 0) - (x < 0)


def direction(a, b, n):
    return sign(b - a) if abs(b - a) <= n / 2 else -sign(b - a)


def name(delta):
    return ("down", "same", "up")[delta + 1]


def verify(start, receipt, frames, now):
    if receipt is None or len(frames) != 3 or receipt.action not in (-1, 0, 1):
        return None
    if not start.capture <= start.ready <= receipt.issued <= receipt.ready <= start.expires:
        return None
    last = receipt.ready
    for f in frames:
        if not last < f.capture <= f.ready <= now <= f.expires:
            return None
        last = f.ready
    try:
        (old, anchor), *views = map(axis, (start,) + frames)
    except ValueError:
        return None
    if any(layout != anchor for _, layout in views):
        return None
    early, late, end = (x for x, _ in views)
    if end != late or end % 1 or old % 1:
        return None
    n = len(anchor[2])
    delta = direction(old, end, n)
    if abs(end - old) not in (0, 1, n - 1):
        return None
    status = "moving" if early % 1 else name(direction(old, early, n))
    return Reading(receipt.action, delta, (status, name(delta)))


def attribution(history):
    """Suffix evidence, never a proof. No inference of ineffectiveness from a null."""
    if not history or not history[-1][1]:
        return "?"
    a, d = history[-1]
    for b, e in reversed(history[-4:-1]):
        if not e or (a == b and d != e):
            break
        if a != b:
            if a * b == -1 and d == -e:
                return "+" if a * d > 0 else "-"
            if d == e:
                return "drift"
            break
    return "?"


class Policy:
    """Proxy chooser with one outstanding decision. No other-world state or rewards."""

    def __init__(self, group, goal, cyclic):
        self.group, self.goal, self.cyclic = group, goal, cyclic
        self.pending = None
        self.reset()
        self.probes = self.sent = 0

    def reset(self):
        self.history = []
        self.profiles = []
        self.mapping = 1
        self.losses = 0
        self.last = None

    def _distance(self, x, n):
        d = abs(x - self.goal)
        return min(d, n - d) if self.cyclic else d

    def _act(self, towards, x, n, effects, claim):
        if self.group == "wait" or not towards or self.sent >= 10:
            return 0, False
        if self.group == "repeat":
            return towards, False
        if self.group == "passive":
            return (0 if self.last else towards), False
        if self.group.startswith("fixed") and self.probes < GROUPS[self.group]:
            return towards * (-1, 0, 1)[self.probes], True
        if self.group.startswith("memory"):
            if claim == "drift" and self.history[-1][1] == towards:
                return 0, False  # visible progress in the desired direction
            if claim == "?" and self.probes < GROUPS[self.group] and self.history:
                last, delta = self.history[-1]
                if last and delta:
                    return -last, True
            if claim in ("+", "-"):
                return min((0, -1, 1), key=lambda a: self._distance((x + effects[a]) % n, n)), False
        return self.mapping * towards, False

    def choose(self, frame, now, forced=None):
        if self.pending or not frame.capture <= frame.ready <= now <= frame.expires:
            raise ValueError("late or pending")
        x, layout = axis(frame)
        n = len(layout[2])
        toward = direction(x, self.goal, n) if self.cyclic else sign(self.goal - x)
        claim = attribution(self.history)
        use_memory = self.group.startswith("memory")
        phase = self.profiles[-1] if self.profiles else "jump"
        effects, guesses = {}, []
        for a in (-1, 0, 1):
            expected = a * self.mapping
            if use_memory and claim == "drift":
                expected = self.history[-1][1]
            if use_memory and claim in ("+", "-"):
                expected = a if claim == "+" else -a
            if not self.cyclic and not 0 <= x + expected < n:
                expected = 0
            effects[a] = expected
            early = {"slide": "moving", "late": "same", "jump": name(expected)}[phase]
            guesses.append((early if expected else "same", name(expected)))
        # A point guess can be checked even when its source remains unresolved.
        action, probe = self._act(toward, x, n, effects, claim) if forced is None else (forced, False)
        plan = Plan(action, probe, guesses[action+1], claim,
                    "no_contrast" if claim == "?" else "suffix", tuple(guesses))
        self.pending = frame, now, plan, x, n
        return plan

    def observe(self, receipt, frames, now, prefix=False):
        start, issued, plan, x, n = self.pending
        self.pending = None
        if not prefix:
            self.probes += int(plan.probe)
            self.sent += int(bool(plan.action))
        r = verify(start, receipt, frames, now)
        if not r or receipt.action != plan.action or receipt.issued != issued:
            self.reset()
            return None
        a, d = r.action, r.delta
        self.history = (self.history + [(a, d)])[-4:]
        if d:
            phase = {"moving": "slide", "same": "late"}.get(r.state[0], "jump")
            self.profiles = [phase]
        if not prefix:
            self.last = a
            # Two contextual arms: with or against the goal. Only observed distance
            # gains update the preference. No counterfactual or state fitting.
            reward = self._distance(x, n) - self._distance(read(frames[-1]), n)
            if a and d:
                toward = direction(x, self.goal, n) if self.cyclic else sign(self.goal - x)
                if self.group.startswith("memory"):
                    self.mapping = a * d
                elif self.group.startswith(("direct", "fixed")):
                    if reward > 0:
                        self.mapping = toward * a
                        self.losses = 0
                    elif reward < 0 and a == toward * self.mapping:
                        self.losses += 1
                        if self.losses >= (2 if self.group == "direct2" else 1):
                            self.mapping *= -1
                            self.losses = 0
        return r
