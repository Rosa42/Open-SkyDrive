"""Per-controller, RAM-only semantic observations and optional CPU preparation.

Only the controller thread mutates this store. The worker receives a frozen
question, never a live offer or an action callback. A matching question may
change where the ordinary decision runs, never whether it is authorized.
"""

from __future__ import annotations

from collections import Counter, OrderedDict
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass
from math import isfinite
from threading import Event
from time import perf_counter


@dataclass(frozen=True, slots=True)
class Fact:
    source: tuple
    channel: str
    version: int
    subject: tuple | str
    value: tuple | str
    seq: int
    captured_seq: int
    revision: int
    captured_ms: float
    until: float


@dataclass(frozen=True, slots=True)
class Question:
    fact: Fact
    revision: int
    prompt: str
    labels: tuple


def _scalar(value):
    return type(value) is int or type(value) is str and 0 < len(value) <= 512


def _semantic(value):
    return _scalar(value) or (type(value) is tuple and 0 < len(value) <= 12 and all(_scalar(v) for v in value))


def _work(encoder, prompt, labels, cancelled):
    start = perf_counter()
    try:
        status = "prepared" if encoder(prompt, dict(labels), cancelled=cancelled) else "skipped"
        if status == "skipped" and cancelled.is_set():
            status = "aborted"
    except Exception:
        # No propagation of raw input, inference errors or decisions to the controller.
        status = "failed"
    return status, round((perf_counter() - start) * 1000, 3)


class DecisionMemory:
    """Bounded facts outlive a voice interruption, but the question does not."""

    def __init__(self, encoder, *, clock, limit=32, ttl_ms=1500):
        if type(limit) is not int or not 0 < limit <= 256 or not isfinite(ttl_ms) or ttl_ms <= 0:
            raise ValueError("Invalid memory bounds")
        self.encoder, self.clock, self.limit, self.ttl = encoder, clock, limit, ttl_ms
        self._pool = ThreadPoolExecutor(max_workers=1, thread_name_prefix="prepare")
        self._source = self._revision = self._seq = self._stamp = None
        self._until = 0
        self._ready = self._closed = False
        self._facts = OrderedDict()
        self._versions = {}
        self._conflicts = set()
        self._seen = set()
        self._final = None
        self._ticket = self._work = None
        self.stats = Counter()

    def _poll(self):
        if self._work is not None and self._work.done():
            if not self._work.cancelled():
                status, ms = self._work.result()
                self.stats[status] += 1
                self.stats["compute_ms"] += ms
                if status != "prepared":
                    self._ticket = None
            self._work = None

    def _retire(self):
        if self._ticket is not None:
            self.stats["retired"] += 1
            self._ticket = None
            if self._work is not None:
                self._cancelled.set()
                self._work.cancel()

    def _reset(self):
        self._retire()
        self._facts.clear()
        self._versions.clear()
        self._conflicts.clear()
        self._seen.clear()
        self._final = None
        self._ready = False

    def advance(self, state, speech):
        """After the complete event batch, before consulting any new candidate."""
        if self._closed:
            return
        self._poll()
        seq, stamp, until = state["seq"], state["ms"], state["expires_ms"]
        source = (state["stream"], state["epoch"], speech.discontinuities)
        if (
            not isfinite(stamp)
            or not isfinite(until)
            or until < stamp
            or type(seq) is not int
            or seq < 0
            or not source[0]
        ):
            self._reset()
            return
        if source != self._source or state.get("reset"):
            self._reset()
        elif seq <= self._seq or stamp <= self._stamp:
            self._reset()
            self.stats["out_of_order"] += 1
            return
        elif seq != self._seq + 1:
            self._reset()
        self._source, self._seq, self._stamp, self._until = source, seq, stamp, until
        self._conflicts.clear()
        self._seen.clear()
        final = getattr(speech, "latest_final", None)
        self._ready = speech.ready and (final is None or bool(final.text.strip()))
        self._final = getattr(speech, "current", None)
        if not self._ready or speech.revision != self._revision:
            self._retire()
        self._revision = speech.revision
        for k, f in list(self._facts.items()):
            if stamp > f.until:
                del self._facts[k]
        if self._ticket and not self._live(self._ticket.fact):
            self._retire()

    def _open(self):
        return self._ready and not self._closed and self._stamp <= self.clock() <= self._until

    def _live(self, f):
        return f is not None and self._facts.get((f.channel, f.subject)) is f and self.clock() <= f.until

    def recall(self, channel, version, subject):
        """Return historical evidence only, without granting freshness or permission."""
        f = self._facts.get((channel, subject))
        return f if f is not None and version == f.version and self._live(f) else None

    def anticipate(self, channel, version, subject, value, prompt, menu, *, capture=None):
        """Do not refresh a prepared fact merely because another frame arrived."""
        self._poll()
        q = self._ticket
        if (
            q
            and q.revision == self._revision
            and q.fact.value == value
            and self.recall(channel, version, subject) is q.fact
            and q.prompt == prompt
            and q.labels == tuple(menu.items())
        ):
            self._seen.add((channel, subject))
            self.stats["unchanged"] += 1
            return False
        fact = self.observe(channel, version, subject, value, capture=capture)
        return self.prepare(fact, prompt, menu)

    def observe(self, channel, version, subject, value, *, capture=None):
        """Record one semantic relation as observed this tick, never a receipt."""
        if (
            not self._open()
            or type(version) is not int
            or version < 0
            or not isinstance(channel, str)
            or not 0 < len(channel) <= 64
            or not _semantic(subject)
            or not _semantic(value)
        ):
            return None
        seq, ms = capture if capture is not None else (self._seq, self._stamp)
        if (
            type(seq) is not int
            or not 0 <= seq <= self._seq
            or not isfinite(ms)
            or not 0 <= ms <= self._stamp
            or self.clock() > ms + self.ttl
        ):
            return None
        key = (channel, subject)
        prior = self._versions.get(channel)
        if prior is not None and version < prior:
            return None
        if version != prior:
            if prior is None and len(self._versions) >= self.limit:
                return None
            self._versions[channel] = version
            for k in list(self._facts):
                if k[0] == channel:
                    del self._facts[k]
            if self._ticket and self._ticket.fact.channel == channel:
                self._retire()
        if key in self._conflicts:
            return None
        old = self._facts.get(key)
        if old and (old.seq == self._seq or key in self._seen or seq <= old.captured_seq or ms <= old.captured_ms):
            if old.value == value and seq >= old.captured_seq and ms >= old.captured_ms:
                return old
            del self._facts[key]
            if len(self._conflicts) >= self.limit:
                self._reset()
                return None
            self._conflicts.add(key)
            if self._ticket and self._ticket.fact is old:
                self._retire()
            self.stats["conflict"] += 1
            return None
        f = Fact(self._source, channel, version, subject, value, self._seq, seq, self._revision, ms, ms + self.ttl)
        self._facts[key] = f
        self._facts.move_to_end(key)
        if len(self._facts) > self.limit:
            self._facts.popitem(last=False)
        if self._ticket and not self._live(self._ticket.fact):
            self._retire()
        self.stats["observed"] += 1
        return f

    def prepare(self, fact, prompt, menu):
        """Starts at most one background job, with no backlog or decision head."""
        self._poll()
        if not (self._open() and self._live(fact) and fact.seq == self._seq):
            return False
        return self._submit(fact, prompt, menu)

    def reserve(self, channel, version, subject, value, prompt, menu, *, capture):
        """Try an extra visible fact without displacing an active request or an older observation."""
        self._poll()
        if (
            self._ticket or self._work or not capture or not self._open()
            or len(self._facts) >= self.limit or (channel, subject) in self._facts
            or self._versions.get(channel, version) != version
        ):
            return None
        fact = self.observe(channel, version, subject, value, capture=capture)
        if not fact:
            return None
        if not self.prepare(fact, prompt, menu):
            self.withdraw(fact)
            return None
        self.stats["reserved"] += 1
        return fact

    def withdraw(self, fact):
        """A denial may discard only the object owned by that proposal."""
        key = fact.channel, fact.subject
        if self._facts.get(key) is fact:
            del self._facts[key]
        if self._ticket and self._ticket.fact is fact:
            self._retire()

    def reconsider(self, fact, instruction, prompt, menu):
        """A new explicit request may use history for encoding only. No TTL refresh."""
        self._poll()
        if (
            not self._open()
            or not self._live(fact)
            or not instruction
            or self._final != instruction
            or self._revision <= fact.revision
            or instruction.end_ms <= fact.captured_ms
            or instruction.end_ms > self._stamp
            or self._ticket is not None
        ):
            return False
        ok = self._submit(fact, prompt, menu)
        self.stats["reconsidered"] += int(ok)
        return ok

    def _submit(self, fact, prompt, menu):
        if self._work is not None:
            self.stats["busy"] += 1
            return False
        labels = tuple(menu.items())
        if len(prompt) > 4096 or not 2 <= len(labels) <= 16 or any(len(k) > 64 or len(v) > 1024 for k, v in labels):
            return False
        q = Question(fact, self._revision, prompt, labels)
        if self._ticket == q:
            return False
        self._retire()
        self._ticket = q
        self._cancelled = Event()
        self._work = self._pool.submit(_work, self.encoder, prompt, labels, self._cancelled)
        self.stats["scheduled"] += 1
        self.stats["scheduled_" + fact.channel] += 1
        return True

    def route(self, normal, channel, version, subject, value, prompt, menu):
        """Caller already has a genuine proposal. Always run the ordinary chooser."""
        self._poll()
        q = self._ticket
        if not q or q.fact.channel != channel:
            return normal
        if (
            not self._open()
            or q.revision != self._revision
            or q.fact.value != value
            or self.recall(channel, version, subject) is not q.fact
            or q.prompt != prompt
            or q.labels != tuple(menu.items())
        ):
            self._retire()
            return normal
        self._ticket = None
        self.stats["matched_" + channel] += 1
        if self._work is None:
            self.stats["matched_ready"] += 1
            return normal
        # Serialize only identical work, on the auxiliary worker. This avoids
        # starting a second backbone while the first is finishing. Never wait
        # in the frame loop. Ordinary controller jobs still guard the result.
        self.stats["matched_busy"] += 1
        return self._pool

    def close(self, *, wait=True):
        if not self._closed:
            self._closed = True
            self._reset()
            self._pool.shutdown(wait=wait, cancel_futures=True)
            self._poll()
