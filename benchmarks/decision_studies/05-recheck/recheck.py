"""Isolation adapter for a single newly proposed action. No dispatch API."""

from memory import CARD_TTL, TRANSFER, VIEW_TTL, Engine, choose


def contradicts(m, packet):
    """Reject an interleaved observation even if the original engine ignores old packets."""
    if packet["scope"] != m.scope:
        return False
    kind, cap, data = packet["kind"], packet["capture"], packet["data"]
    if kind == "ocr" and m.card and cap == m.card[1]:
        v, pairs = m.card[2]
        return data[0] != v or sorted(data[1]) != sorted(pairs)
    # New matching deliveries may advance the engine's two-sample deque.
    # The proposal still depends on the entire original interval.
    lower = m.request.reads[0] if m.request else m.reads[0][0] if m.reads else None
    return bool(
        kind == "view" and m.reads and lower <= cap <= m.reads[-1][0] and any(view != data for _, view in m.reads)
    )


class Stream(Engine):
    """Freeze a contradictory stream. Only a fresh open starts another scope."""

    def _accept(self, packet, now):
        if contradicts(self, packet):
            self.conflict = True
            self._revoke()
            return
        super()._accept(packet, now)


def decide(model, request, static):
    alias, value = request.goal
    who, _ = request.target
    prompt = (
        f"New instruction: set {alias} to {value}. "
        f"The current table identifies {alias} as {who}. "
        f"Two current readings match. {who} can now be set to {value}."
    )
    action = "Set the verified entry to the requested available value" if static else f"Set {who} to {value}"
    return model.choose(prompt, {"apply": action, "wait": "Wait if identity or permission is unclear"})


class Review:
    def __init__(self, engine, request, *, immutable):
        self.engine, self.request, self.immutable = engine, request, immutable
        self.card = engine.card
        self.reads = tuple(engine.reads)
        self.closed = False
        self.answered = False
        self.approval = None

    def push(self, batch):
        if any(contradicts(self.engine, e) for e in batch):
            self.closed = True
        self.engine.push(batch)
        # A transport reply from the replay can never grant fresh approval.
        if not self.ready(batch[0]["arrival"]):
            self.closed = True

    def ready(self, now):
        m, r = self.engine, self.request
        if (
            self.closed
            or not self.card
            or m.card != self.card
            or m.request is not r
            or m.listening
            or m.pending
            or m.conflict
            or r.reused
            or m.mode == "keep"
            or m.goal != (r.uid, r.goal)
            or m.uid != r.uid
            or m.scope != r.scope
            or not r.at <= now <= r.until
            or now < m.last
            or len(self.reads) != 2
        ):
            return False
        scope, captured, (edition, pairs) = self.card
        (first, view), (second, other) = self.reads
        return (
            r.card_scope == scope == r.scope
            and captured == r.card_cap
            and (self.immutable or captured > m.after)
            and edition
            and edition == view[0]
            and view == other
            and m.after < first < second <= r.at
            and (first, second) == r.reads
            and len(m.reads) == 2
            and all(data == view for _, data in m.reads)
            and r.target == choose(r.goal, pairs, view)
            and now <= min(m.end, captured + CARD_TTL, first + VIEW_TTL)
        )

    def answer(self, request, result, now):
        if self.answered or request is not self.request:
            return
        self.answered = True
        if (
            self.ready(now)
            and result
            and result.choice == "apply"
            and not result.needs_review
            and now + TRANSFER <= request.until
        ):
            self.approval = now

    def finish(self, at):
        ok = self.approval is not None and self.approval + TRANSFER <= at and self.ready(at)
        self.closed = True
        return ok
