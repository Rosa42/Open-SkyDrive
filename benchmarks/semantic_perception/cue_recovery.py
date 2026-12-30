"""Revalidate one interrupted, visually repeating shortcut. No input dispatch."""

from __future__ import annotations

from copy import deepcopy
from math import isfinite
import re


def _addressed(bindings, key, utterance):
    """An exact, unquoted continuation addressed to the sole named listener."""
    visual = [b for b in bindings if not b["heard"]]
    voice = [b for b in bindings if b["heard"]]
    if len(visual) != 1 or len(voice) != 1 or visual[0]["key"] != key or voice[0]["key"] == key:
        return False
    target = re.fullmatch("([a-z]+),? +([a-z]+)", voice[0]["heard"].casefold().strip())
    action = visual[0]["visible"].strip().casefold()
    if not target or target[2] != voice[0]["visible"].casefold() or not re.fullmatch("[a-z]{3,}", action):
        return False
    listener, interrupt = target.groups()
    if action == interrupt:
        return False
    # Only a small set of regular gerunds. Reject additional clauses, questions,
    # corrections and reported speech, including a quoted whole command.
    stem = action[:-1] if action.endswith("e") and not action.endswith("ee") else action
    if re.fullmatch("[^aeiou]*[aeiou][b-df-hj-np-tvz]", action):
        stem += action[-1]
    negative = ""
    if "don't " + interrupt in [s.casefold() for s in voice[0]["exclusions"]]:
        negative = rf"(?:don['’]t {interrupt},? )?"
    pattern = rf"{listener},? {negative}(?:keep|continue|resume) {stem}ing[.!]?"
    return re.fullmatch(pattern, " ".join(utterance.casefold().split())) is not None


class CueBoundary:
    """Invalidate prior observations even if the very first choice has not been sent."""

    def __init__(self, state, events, previous):
        self.ms = max(state["ms"], previous.ms if previous else state["ms"])
        for event in events:
            stamp = event.get("end_ms")
            if event["kind"] in ("gap", "error") and type(stamp) in (int, float) and isfinite(stamp):
                self.ms = max(self.ms, stamp)
        self.read_ms = self.ms
        self.read_seq = state["seq"]
        self.waiting = True

    def refresh(self, controller, state):
        if not self.waiting:
            return
        if controller.reader is not None:
            if "text" in controller.jobs:
                # Let the current job finish before touching its cache. Leave
                # one idle tick even if decoding exceeded the usual interval.
                controller.deadlines["text"] = state["ms"] + 250
                return
            controller.reader.cache.clear()
            controller.deadlines.pop("text", None)
            self.read_ms, self.read_seq = max(self.ms, state["ms"]), state["seq"]
        self.waiting = False

    def fresh(self, options, state, speech):
        """Filter *after* matching, so old duplicates can veto but cannot grant."""
        current = speech.sentences[-1] if speech.sentences else None
        valid = []
        for entry, obj in options:
            if entry["heard"] and (not current or current.onset_ms is None or current.onset_ms <= self.ms):
                continue
            if obj is not None:
                stamp = obj.get("evidence", {}).get("text", {})
                ms, seq = stamp.get("ms"), stamp.get("seq")
                # The shortcut-only view carries an original text time but no
                # text sequence. A frame sequence, when present, must agree.
                if self.waiting or not isinstance(ms, (float, int)) or not self.read_ms < ms <= state["ms"]:
                    continue
                if seq is not None and not (type(seq) is int and self.read_seq < seq <= state["seq"]):
                    continue
            valid.append((entry, obj))
        return valid


class Recovery:
    """One quarantine per break. Only the opt-in mode retains recoverable cycles."""

    def __init__(self, controller, state):
        self.bindings = deepcopy(controller.bindings)
        self.instructions = controller.instructions
        self.cycles = dict(controller.cycles)
        # Only positive receipts reach issued. Visual identities are (epoch,
        # id) pairs. Speech ids are integers and remain independently usable.
        self.keys = {key.casefold() for key, ident in controller.issued if isinstance(ident, tuple)}
        for cycle in self.cycles.values():
            # A departure from the pre-gap history alone cannot arm recovery.
            cycle.away = cycle.ready = False
        self.scope = state["stream"], state["epoch"]
        self.gap_ms = controller._cue_boundary.ms
        self.revision = None
        self.read_after = None
        self.capture = None
        self.off = False
        self.reserved = None
        self.closed = False

    def observe(self, controller, state):
        """Continue observation even while awaiting a final. Drop stale worker results."""
        if self.revision != controller.speech.revision:
            self.cancel(controller)
            self.revision = controller.speech.revision
            self.read_after = None
            self.capture = None
            self.closed = False
        if (
            self.scope != (state["stream"], state["epoch"]) or state.get("reset")
            or any(not c.can_track for c in self.cycles.values())
        ):
            self.cancel(controller)
            # Lose the evidence, never the restriction. An OCR ID or epoch
            # restart is not an independent grant to use the same key.
            self.cycles.clear()
            return True
        for key, old in self.cycles.items():
            current = controller.cycles.get(key)
            # Only the positive transport receipt installs a replacement cycle.
            if current is not None and current is not old and current.start == self.reserved:
                self.keys.discard(key.casefold())
                return bool(self.keys)
            if old.away and old.reason == "await_visual_return" and old.last > self.gap_ms:
                self.off = True
        return True

    @staticmethod
    def cancel(controller):
        job = controller.jobs.pop("cue_recovery", None)
        if job:
            job[0].cancel()

    def veto(self, controller):
        """Evidence went away while choosing. Never resurrect even a completed result."""
        if "cue_recovery" in controller.jobs:
            self.cancel(controller)
            self.closed = True

    def ready(self, controller, state, options):
        """Require an independent, post-final read at the original, recovered site."""
        voice = controller.speech.current
        if self.closed or not self.off or not voice or not voice.onset_ms or len(options) != 1:
            return False
        entry, obj = options[0]
        key = entry["key"]
        cycle = self.cycles.get(key)
        if (
            len(self.cycles) != 1 or not cycle or controller.cycles.get(key) is not cycle
            or not cycle.ready or not cycle.valid or cycle.box != cycle.site
            or controller.issued.get((key, (cycle.epoch, cycle.identity))) != cycle.ms
            or controller.bindings != self.bindings or controller.instructions != self.instructions
            or not obj or obj.get("status") != "visual_return" or obj["id"] != cycle.identity
            or not self.gap_ms < voice.onset_ms <= voice.end_ms <= state["ms"] <= state["expires_ms"]
            or state["expires_ms"] >= voice.end_ms + 3000
            or not _addressed(controller.bindings, key, voice.text)
        ):
            return False
        if self.read_after is None:
            # Never mutate an active OCR worker's cache. The next scheduled
            # detection must actually read the text, not replay an old patch.
            if controller.reader is not None and "text" not in controller.jobs:
                controller.reader.cache.clear()
                controller.deadlines.pop("text", None)
                self.read_after = state["seq"]
            return False
        matches = [o for o in state["objects"] if o.get("text") == cycle.caption]
        if len(matches) != 1:
            return False
        original = matches[0]
        evidence = original.get("evidence", {})
        text = evidence.get("text", {})
        seq, ms = text.get("seq"), text.get("ms")
        if not (
            original["id"] == cycle.identity and tuple(original["box"]) == cycle.site
            and original.get("status") in ("tracked", "observed") and set(evidence) == {"text"}
            and "text_projection" not in original and "text_rows" not in original
            and type(seq) is int and self.read_after < seq <= state["seq"]
            and isinstance(ms, (float, int)) and voice.end_ms < ms <= state["ms"]
        ):
            return False
        # Later matching reads only corroborate the sample used to choose.
        # Never relabel an answer with an OCR frame the worker did not see.
        if self.capture is None:
            self.capture = seq, ms
        first, stamp = self.capture
        return (
            ((seq, ms) == self.capture or (seq > first and ms > stamp))
            and state["expires_ms"] - stamp <= cycle.ttl
        )

    def decide(self, controller, options, choose):
        """One fresh choice for this revision. Never populate the ordinary cue cache."""
        voice = controller.speech.current
        entry, obj = options[0]
        menu = ((entry["meaning"], entry["key"], obj["text"], entry["heard"]),)
        scope = (menu, voice.text, self.scope, self.revision, voice.id, obj["id"], self.capture[0])
        job = controller.jobs.get("cue_recovery")
        if not job:
            controller.jobs["cue_recovery"] = (
                controller.workers.submit(choose, controller.decider, options, voice.text), scope
            )
            return None
        if job[1] != scope:
            self.veto(controller)
            return None
        if not job[0].done() or scope[-1] >= controller.latest["seq"]:
            return None
        reply = job[0].result()
        controller.jobs.pop("cue_recovery")
        controller._record("cue_choice", reply, scope, speculative=False, cue_recovery=True)
        self.closed = True
        return reply
