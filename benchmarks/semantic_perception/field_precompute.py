"""At most one speculative parser call for the current field form.

The worker receives the same immutable strings and private label lists as a
normal parse. A partial cannot update the form. Only an identical, current
final may join the call, through the normal validation and proposal path.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass
import re

if __package__:
    from . import spoken_fields as sf
else:
    import spoken_fields as sf


_WINDOW_MS = 2400


def _single_edit(instructions, text, rows, cols):
    """Conservative scheduling filter only. Never supply the result as an edit."""
    if not text or len(text) > 512 or not instructions or len(instructions) > 8192:
        return None
    r, c = sf._registry(rows, False), sf._registry(cols, True)
    if not r or not c:
        return None
    tagged = sf._mark(text, r, c)
    static = sf._mark(instructions, {}, c)
    if not tagged or static is None:
        return None
    if any(
        p.search(tagged)
        for p in (
            sf._DENY,
            sf._UNSAFE,
            sf._CORRECTION,
            sf._TOTAL,
            sf._EXTREME,
            sf._BAD_NUMBER,
            sf._BULK,
        )
    ) or re.search(r"[?!;]|\b(?:not|until|when|before|after|instead|stop|halt|pause|wait|delay|defer)\b", tagged):
        return None
    if any(len(p.findall(tagged)) != 1 for p in (sf._ROW, sf._COLUMN, sf._SET)):
        return None
    clause = sf._spoken_clauses(tagged)[-1]
    request = re.sub(r"^(?:(?:can|could|will|would) you )?(?:please )?", "", clause)
    verb = sf._SET.match(request)
    if not verb or " " in verb.group():
        return None
    matches = list(sf._NUMBER.finditer(tagged))
    if len(matches) != 1 or tagged[matches[0].end() :] not in ("", "."):
        return None
    # A single word or digit is frequently just a prefix of a longer number.
    raw = matches[0].group()
    if not re.fullmatch(r"[0-9]{2,}", raw) and len(sf._WORD.findall(raw)) < 2:
        return None
    evidence = sf._evidence(static, tagged)
    if not evidence:
        return None
    copy, changes, totals, guidance = evidence
    if copy or totals or guidance or len(changes) != 1:
        return None
    (row, col), value = next(iter(changes.items()))
    if not re.fullmatch(r"0|[1-9][0-9]{0,10}", value):
        return None
    label = rows[int(row[6:])]
    if sf._TOTAL.fullmatch(label.casefold()):
        return None
    return label, cols[int(col[6:])], value


def _scope(form, speech, rows, cols):
    panel = form.panel
    if (
        type(getattr(speech, "revision", None)) is not int
        or type(getattr(speech, "discontinuities", None)) is not int
        or not panel
        or not panel.register
        or panel.ms != form.last_grid
        or panel.fingerprint != (tuple(rows), tuple(cols))
        or panel.fingerprint != form.fingerprint
        or panel.identity[-1] != form.audio_generation
        or speech.discontinuities != form.audio_generation
        or form.pending
        or form.committed
        or form.overflow
        or form.unresolved
        or form.comparison
        or form.revalidating
        or form.paused_panel
        or form.recovery
        or form.sent - form.verified
    ):
        return None
    return (
        form.instructions,
        form.plan,
        form.since,
        form.version,
        form.fingerprint,
        panel.identity,
        panel.epoch,
        panel.register,
        panel.box,
        panel.digest,
        panel.signature,
    )


@dataclass
class _Attempt:
    scope: tuple
    revision: int
    voice: object
    address: tuple
    start: float
    seq: int
    ms: float


class ReadAhead:
    """Main thread owns this slot. Never await a future on the observation path."""

    WAIT = object()

    def __init__(self):
        self.tried = self.checked = self.job = self.active = None

    @staticmethod
    def matches(result, instructions, voice, rows, cols):
        """A model decline or different proposal must stay a decline."""
        fact = _single_edit(instructions, voice.text, rows, cols) if voice.final else None
        if not fact or not isinstance(result, dict):
            return False
        row, column, amount = fact
        return result == dict(copy=[], assign=[dict(row_label=row, column_label=column, value=amount)], sum=[])

    def _discard(self):
        self.active = None
        # A running call can no longer be cancelled. Keep that slot occupied
        # until drained, without blocking ordinary final requests.
        if self.job is not None and (self.job.cancel() or self.job.done()):
            self.job = None

    def inspect(self, form, speech, workers, rows, cols, external, spoken_rows):
        """Return a future only for the sole, matching, current sealed request."""
        attempt = self.active
        voices = speech.sentences
        voice = voices[-1] if voices else None
        if not attempt and (not voice or voice.final):
            if self.job is not None and self.job.done():
                self.job = None
            return None
        scope = _scope(form, speech, rows, cols)
        panel = form.panel
        if (
            not scope
            or not voice
            or getattr(voice, "onset_ms", None) is None
            or not form.since <= voice.onset_ms <= voice.end_ms <= panel.ms
            or panel.ms - voice.end_ms > _WINDOW_MS
            or voice.final != speech.ready
        ):
            self._discard()
            return None
        key = speech, speech.discontinuities, voice.id
        if attempt is None:
            if (
                form.deferred
                or self.tried == key
                or self.checked == (key, speech.revision)
                or self.job is not None
                and not self.job.done()
            ):
                return None
            self.checked = key, speech.revision
            candidate = _single_edit(form.instructions, voice.text, rows, cols)
            if not candidate or candidate[:2] in form.targets or candidate[1] in form.sums:
                return None
            # Leave even corroborated spelling substitutions to final processing.
            if spoken_rows(voice.text, rows, cols, external) != rows:
                return None
            self.tried = key
            self.job = workers.submit(sf.extract, form.instructions, voice.text, list(rows), list(cols))
            self.active = _Attempt(
                deepcopy(scope), speech.revision, voice, candidate[:2], panel.ms, panel.seq, panel.ms
            )
            return None
        if (
            self.job.cancelled()
            or key != self.tried
            or scope != attempt.scope
            or panel.seq != attempt.seq + 1
            or not 0 < panel.ms - attempt.ms <= 250
            or panel.ms - attempt.start > _WINDOW_MS
            or voice.text != attempt.voice.text
            or voice.onset_ms != attempt.voice.onset_ms
            or voice.end_ms < attempt.voice.end_ms
            or speech.revision != attempt.revision + int(voice.final)
            or form.deferred != ({voice.id: voice} if voice.final else {})
            or voice.final
            and speech.current != voice
            or attempt.address in form.targets
            or attempt.address[1] in form.sums
            or spoken_rows(voice.text, rows, cols, external) != rows
        ):
            self._discard()
            return None
        previously_sealed = attempt.voice.final
        attempt.seq, attempt.ms, attempt.voice = panel.seq, panel.ms, voice
        if not voice.final:
            return None
        # Two matching, consecutive post-final panels precede any use of
        # this result. The ordinary stable-target check still follows.
        if not previously_sealed or not self.job.done():
            return self.WAIT
        job = self.job
        self.active = self.job = None
        return job
