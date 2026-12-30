"""One passive candidate gate. Inputs are delivered public packets only."""
from dataclasses import dataclass, replace

PROCESS = 2      # fixed simulated ms per delivery batch
TRANSFER = 12    # reserve to finish dispatch, no dispatch in this study
CARD_TTL = 850
VIEW_TTL = 200


@dataclass(frozen=True)
class Request:
    serial: int
    scope: str
    uid: int
    goal: tuple
    target: tuple
    card_scope: str
    card_cap: int
    reads: tuple
    at: int
    until: int
    reused: bool = False


def choose(goal, pairs, view):
    """Same public rule for all arms. Resolve a name, then test availability."""
    code, want = goal
    _, count, options, rows, exclusive = view
    names = dict(pairs)
    values = dict(rows)
    if (len(names) != len(pairs) or len(set(names.values())) != count
            or len(pairs) != count or set(names.values()) != set(values)
            or len(rows) != count or code not in names or want not in options
            or len(set(options)) != len(options)
            or any(v not in options for v in values.values())):
        return None
    who = names[code]
    if values[who] == want or (exclusive and want in values.values()):
        return None
    return who, want


class Engine:
    def __init__(self, mode):
        assert mode in ("clear", "split", "keep")
        self.mode = mode
        self.scope = self.card = self.pending = self.late = None
        self.conflict = False
        self.uid = self.rev = self.serial = 0
        self.listening = False
        self.last = -1
        self._revoke()

    def _revoke(self):
        self.approved = self.request = self.goal = None
        self.reads = []
        self.after = -1

    def _interrupt(self):
        if self.mode != "keep":
            self._revoke()
        if self.mode == "clear":
            self.card = None

    def _speech(self, kind, data, now):
        uid, rev, text = data
        if kind == "onset":
            self._interrupt()
            self.listening = uid > self.uid and rev == 1
            self.uid, self.rev = max(self.uid, uid), rev
            return
        if not self.listening or uid != self.uid or rev != self.rev + 1:
            self._interrupt()
            self.listening = False
            return
        self.rev = rev
        if kind == "partial":
            return
        self.listening = False
        parts = text.split()
        if len(parts) == 3 and parts[0] == "give":
            self._revoke()
            self.goal = (uid, tuple(parts[1:]))
            self.after = now
        elif text or self.mode != "keep":
            self._revoke()

    def _accept(self, e, now):
        kind, scope, cap, data = (e[k] for k in ("kind", "scope", "capture", "data"))
        if kind == "open":
            if self.mode != "keep":
                self._revoke()
                self.card = self.pending = None
                self.conflict = False
            self.scope, self.end = scope, data
            self.uid = self.rev = 0
            self.listening = False
            return
        if scope != self.scope and self.mode != "keep":
            return
        if kind in ("onset", "partial", "final"):
            self._speech(kind, data, now)
        elif kind == "gap":
            self._revoke()
            self.card = None
            self.listening = False
        elif kind == "reply":
            if self.request and data == self.request.serial and now + PROCESS + TRANSFER <= self.request.until:
                self.approved = self.request
        elif kind == "sent":
            # A transport echo can arrive after the old request was revoked.
            serial, self.pending = data
            if self.approved and self.approved.serial == serial:
                self._revoke()
            else:
                self.reads = []
                self.request = self.approved = None
                self.after = now
        elif kind == "ocr":
            if self.card and data[0] == self.card[2][0] and sorted(data[1]) != sorted(self.card[2][1]):
                self.conflict = True
                self._revoke()
            if self.card is None or cap > self.card[1]:
                self.card = (scope, cap, data)
        elif kind == "view":
            if not self.goal or cap <= self.after:
                return
            if self.reads and cap <= self.reads[-1][0]:
                if any(t == cap and v != data for t, v in self.reads):
                    self._revoke()
                return
            if self.reads and data != self.reads[-1][1]:
                self.reads = []
                self.request = self.approved = None
            self.reads = (self.reads + [(cap, data)])[-2:]
        else:
            raise ValueError(kind)

    def push(self, batch):
        now = batch[0]["arrival"]
        assert now > self.last and all(x["capture"] <= x["arrival"] == now for x in batch)
        self.last = now
        # Do not publish mid-batch. An onset later in this batch can revoke everything.
        for e in batch:
            self._accept(e, now)
        ready = now + PROCESS
        if self.mode == "keep" and self.approved and ready + TRANSFER <= self.approved.until:
            if self.listening or self.uid != self.approved.uid:
                return replace(self.approved, at=ready, reused=True)
        if self.conflict or self.request or not self.goal or not self.card or len(self.reads) != 2:
            return None
        source, card_cap, (version, pairs) = self.card
        (first, view), (second, _) = self.reads
        if not version or view[0] != version:
            return None
        uid, goal = self.goal
        target = choose(goal, pairs, view)
        if not target:
            return None
        until = min(self.end, card_cap + CARD_TTL, first + VIEW_TTL)
        req = Request(self.serial + 1, self.scope, uid, goal, target, source,
                      card_cap, (first, second), ready, until)
        if ready + TRANSFER > until:
            self.late = req
            return None
        if self.pending:
            name, value = self.pending
            if dict(view[3]).get(name) != value:
                return None
            self.pending = None  # verified current state only, not causation
        self.serial += 1
        self.request = req
        return req
