"""03-value. Public raster, observer, schedulers and fixed archive decision. No world imports."""
from dataclasses import dataclass

A, TIMER, CURRENT, B, SHUFFLE = "original", "timer", "current", "forecast", "shuffled"
DEADLINE = 1000
ANCHOR = 480
STEP = 40
SLOTS = tuple(t for t in range(STEP, DEADLINE, STEP) if t != ANCHOR)
LIFETIME = 100
SEND = 4
SERVICE = 12


@dataclass(frozen=True)
class Config:
    k: int
    phase: int
    radius: int
    fast: int
    pad: int
    cutoff: int = 24


@dataclass(frozen=True)
class Raster:
    axis: str
    band: bytes
    rows: tuple[bytes, ...]


@dataclass(frozen=True)
class Frame:
    # Sensor-side transport envelope. Only Thumb / Review reach the decision code.
    capture: int
    cheap_at: int
    fine_at: int
    pixels: Raster


@dataclass(frozen=True)
class Thumb:
    capture: int
    available: int
    gap: int | None
    width: int
    reason: str


@dataclass(frozen=True)
class Review:
    capture: int
    available: int
    state: str
    reason: str


@dataclass(frozen=True)
class Advice:
    request: bool
    window: tuple[float, float] | None
    reason: str


@dataclass(frozen=True)
class Order:
    issued: int
    expires: int
    reason: str


@dataclass
class Trace:
    views: list
    advice: list
    orders: list
    reviews: list
    send: tuple | None
    receipt: int | None
    readback: tuple | None


def thumbnail(frame, key):
    image = frame.pixels
    lo, hi = image.band.find(1), image.band.rfind(1)
    row = image.rows[0]
    candidates = []
    x = row.find(1)
    while x != -1:
        if (image.rows[1][x], image.rows[2][x]) == key[1:3]:
            candidates.append(x)
        x = row.find(1, x+1)
    if len(candidates) != 1:
        reason = "ambiguous" if candidates else "unseen"
        return Thumb(frame.capture, frame.cheap_at, None, hi-lo, reason)
    x = candidates[0]
    gap = x-lo if image.axis in ("E", "S") else hi-x
    return Thumb(frame.capture, frame.cheap_at, 2*round(gap/2), hi-lo, "")


def inspect_roi(frame, key):
    # Full 16-stripe anonymous image. Read all columns, including negative examples.
    pix = frame.pixels
    hits = [x for x, col in enumerate(zip(*pix.rows, strict=True)) if col == key]
    if len(hits) != 1:
        state, reason = "unknown", "multiple" if hits else "no_exact_match"
    else:
        state, reason = ("in" if pix.band[hits[0]] else "out"), "unique"
    return Review(frame.capture, frame.fine_at, state, reason)


def decide(reviews):
    # First fresh verified exposure wins. This read-only log action does not affect the gauge.
    for r in sorted(reviews, key=lambda x: x.available):
        if r.state == "in" and r.capture <= r.available and r.available + SEND <= min(
            DEADLINE, r.capture + LIFETIME
        ):
            return (r.capture, r.available + SEND)
    return None


def predict(views, now, shuffle):
    if len(views) < 2:
        return None, "cold"
    p, v = views[-2:]
    if v.gap is None or p.gap is None:
        return None, "identity"
    if v.capture - p.capture != STEP or now-v.capture > STEP or v.width != p.width:
        return None, "stale"
    delta = v.gap - p.gap
    if shuffle:
        # Permute the delivered suffix only. Retain the real current anchor.
        chain = [v.gap, p.gap]
        for old in views[-3:-5:-1]:
            if old.gap is None or v.capture-old.capture != len(chain)*STEP:
                break
            chain.append(old.gap)
        j = 1 + (now // STEP) % (len(chain)-1)
        delta = chain[j] - chain[(j+1) % len(chain)]
    if delta <= 0:
        return None, "not_approaching"
    speed = delta / STEP
    low = v.capture - v.gap / speed
    high = v.capture + (v.width-v.gap) / speed
    if low > v.capture + 180 or high <= now:
        return None, "outside_horizon"
    return (low, min(high, v.capture+180)), "ok"


def schedule(arm, cfg, now, views, used, shadow=False):
    # A blind clock polls every 40 ms. No actual next timestamp or future pixels.
    forecast, reason = (None, "off")
    if arm in (B, SHUFFLE) or shadow:
        forecast, reason = predict(views, now, arm == SHUFFLE)
    last = views[-1] if views else None
    current = False
    if last and last.gap is not None and now-last.capture <= 60:
        fast = len(views) >= 2 and views[-2].gap is not None and (
            last.capture-views[-2].capture == STEP and last.gap-views[-2].gap >= cfg.cutoff)
        margin = cfg.fast if fast else cfg.radius
        current = -margin <= last.gap <= last.width
    hit = False
    if forecast is not None:
        low, high = forecast
        hit = low-cfg.pad <= now+20 <= high+cfg.pad
    if arm == TIMER:
        slots = sorted((cfg.phase + j * len(SLOTS) // cfg.k) % len(SLOTS) for j in range(cfg.k))
        request = used < cfg.k and now+20 >= SLOTS[slots[used]]
        rule = "timer"
    elif arm in (B, SHUFFLE) and forecast is not None:
        request, rule = hit, "window"
    else:
        request, rule = current, "current"
    return Advice(request, forecast, rule + "/" + reason)


def run(frames, key, arm, cfg, shadow=False):
    # Separate sensor transport and single-worker check queue. No reads are decided
    # from undelivered evidence. At equal time a capture precedes a new order.
    views, advice, orders, reviews = [], [], [], []
    frame_iter = iter(frames)
    next_frame = next(frame_iter, None)
    in_flight, pending, used = [], None, 0
    returns, send, receipt, readback = [], None, None, None
    for t in range(0, DEADLINE, STEP):
        f = None
        if next_frame and next_frame.capture == t:
            f = next_frame
            in_flight.append(thumbnail(f, key))
            anchor = t == ANCHOR
            if anchor or (pending and pending.issued < t <= pending.expires):
                assert f.fine_at >= t + SERVICE
                returns.append(inspect_roi(f, key))
                if not anchor:
                    used += 1
                    pending = None
            next_frame = next(frame_iter, None)
        now = t + 20
        # Deliver each result at its exact timestamp, even between clock ticks.
        # The logger is separate from the display and never frees audit quota.
        until = now if t < 960 else DEADLINE
        for r in sorted(returns, key=lambda item: item.available):
            if r.available <= until:
                returns.remove(r)
                reviews.append(r)
                if send is None:
                    send = decide([r])
                    if send:
                        receipt = send[1]+1  # dispatched, no assertion of success
        if receipt and not readback and f and f.capture > receipt:
            # Separate simulated log pane. The mark cannot verify entry or change the gauge.
            readback = (f.capture, f.cheap_at)
        due = sorted((v for v in in_flight if v.available <= now), key=lambda v: v.available)
        for v in due:
            in_flight.remove(v)
            if not views or v.capture > views[-1].capture:
                views.append(v)
        if pending and pending.expires < now+20:
            pending = None
        if arm == A or now+20 in (ANCHOR, DEADLINE):
            continue
        choice = schedule(arm, cfg, now, views, used, shadow)
        if used == cfg.k or pending:
            continue
        force = now+20 >= DEADLINE - STEP*(cfg.k-used)
        advice.append((now, views[-1].capture if views else None, choice, force))
        if force or choice.request:
            rule = "reserve" if force and not choice.request else choice.reason.split("/")[0]
            pending = Order(now+1, now+81, rule)
            orders.append(pending)
    # Late results are for diagnosis only. They can never change the sent action.
    reviews.extend(sorted(returns, key=lambda r: r.available))
    return Trace(views, advice, orders, reviews, send, receipt, readback)
