"""Single-use, opt-in PM bridge to the pinned Verified runner. No VM or input API.

Only the trusted host constructs this bridge, holds the exclusive dispatch lock
and enforces deadlines. The policy sees (instruction, clean PNG, history, hint).
bind(seq, png) returns HostFacts with the current pixel digest in frame.
refresh(seq) must independently observe the same binding, permissions and pixels.
authorize(facts, action) checks the exact action and returns its local operation.
reserve(facts, action, operation) atomically rechecks the source ledger, binding,
permission and idempotency key, then persists a fresh opaque action ID before send.
readback(action_id, post_digest) obtains an independent business result from
the host, persists it and returns 'ok', 'failed' or 'unknown'. A digest is not
evidence of success. Any unresolved reservation requires external reconciliation.

Trusted callers independently attest corrections, trial order, costs, reset,
loads, cleanup, scorer and safety before submitting a pair to receipts.audit.
Shadow diagnostics are separate from the empty arm. Use checked_episode for a
real guest. The bare episode entry is for isolated protocol tests.
"""

from __future__ import annotations

from copy import deepcopy
from dataclasses import dataclass, replace
from hashlib import sha256
from uuid import uuid4

from procedural_memory.dispatch_advisor import DispatchAdvisor, HostFacts

from .plan import digest, opaque, require


@dataclass(frozen=True)
class Pick:
    action: dict
    choice: str = "none"


class GuestPolicy:
    def __init__(
        self,
        advisor,
        choose,
        bind,
        *,
        refresh=None,
        authorize=None,
        reserve=None,
        readback=None,
        record=None,
        correction=None,
    ):
        require(type(advisor) is DispatchAdvisor and callable(choose) and callable(bind), "invalid pilot")
        self.advisor = advisor
        self._choose, self._bind = choose, bind
        self._refresh, self._authorize = refresh, authorize
        self._reserve, self._readback = reserve, readback
        self._record, self._correction = record, correction
        self._session = uuid4().hex
        self._started = False
        self._wait = self._open = self._proposal = self._facts = self._action = None
        self._completed = set()
        self.pending = None
        self.events, self.decisions, self.readbacks = [], [], []

    def run(self, runner, *args, **kwargs):
        """Pass the trusted adapter and its arguments up to, but excluding, decide."""
        require(not self._started and "record_step" not in kwargs, "single-use paired callbacks required")
        self._started = True
        try:
            result = runner(*args, self._decide, record_step=self._step, **kwargs)
            if result["status"] == "scored":
                require(
                    self.pending is None
                    and self._open is None
                    and self.decisions
                    and result["steps"] == len(self.decisions),
                    "missing step evidence",
                )
            return result
        finally:
            self._action = None

    @staticmethod
    def _hits(result):
        return [version for _, version in result.guards + result.candidates]

    def _decide(self, instruction, png, history):
        require(self.pending is None and self._open is None, "reconciliation required")
        seq = len(self.decisions) + 1
        pixels = sha256(png).hexdigest()[:32]
        require(not self.decisions or self.decisions[-1]["after"] == pixels, "wrong observation")
        observed = self._bind(seq, png)
        require(type(observed) is HostFacts and observed.frame == pixels, "unbound pixels")
        # Equal pixels at different observation times are distinct observations.
        revision = digest([self._session, seq, pixels])[:32]
        facts = replace(observed, frame=revision)
        suggestion = self.advisor.resume(self._wait, facts) if self._wait else self.advisor.suggest(facts)
        require(suggestion.kind in ("HANDOFF", "PROPOSE", "REOBSERVE"), "no permitted decision")
        self._wait = suggestion if suggestion.wait_for else None
        if suggestion.kind == "REOBSERVE":
            pick = Pick({"action": "wait"})
        else:
            pick = self._choose(instruction, png, history, suggestion.hint)
        require(type(pick) is Pick and type(pick.action) is dict, "one explicit response required")
        choices = ("adopted", "rejected") if suggestion.selected else ("none",)
        require(type(pick.choice) is str and pick.choice in choices, "invalid choice")
        action = deepcopy(pick.action)
        kind = action["action"]
        require(pick.choice != "adopted" or kind not in ("done", "wait", "infeasible"), "no linked input")
        self._facts, self._proposal, self._action = facts, suggestion, action
        self._open = dict(
            seq=seq,
            frame=pixels,
            binding=facts.binding,
            queries=[self._hits(suggestion)] if suggestion.queried else [],
            blocked=[] if suggestion.shadow_kind else [v for _, v in suggestion.triggered],
            offer=suggestion.selected[1] if suggestion.selected else None,
            choice=pick.choice,
            hint_bytes=suggestion.hint_bytes,
            action=kind,
            action_id=None,
            delivery="none",
            effect="none",
            after=None,
            rework=None,
        )
        self._phase = "new"
        return deepcopy(action)

    def _before_input(self, d):
        require(
            all(callable(hook) for hook in (self._refresh, self._authorize, self._reserve, self._readback)),
            "input disabled",
        )
        observed = self._refresh(d["seq"])
        require(type(observed) is HostFacts and observed.frame == d["frame"], "stale screen")
        facts = replace(observed, frame=self._facts.frame)
        require(facts == self._facts, "changed scope")
        checked = self.advisor.recheck(self._proposal, facts)
        require(checked.kind in ("HANDOFF", "PROPOSE") and not d["blocked"], "advice withdrawn")
        if checked.queried:
            d["queries"].append(self._hits(checked))
        operation = self._authorize(facts, deepcopy(self._action))
        shelf = self.advisor.shelf
        require(shelf is None or not shelf.revoked, "withdrawn during authorization")
        require(type(operation) is str and operation in facts.allowed, "outside authority")
        require(d["choice"] != "adopted" or checked.operation == operation, "adoption mapping mismatch")
        self._effect_key = (facts.target, facts.binding, facts.intent, operation)
        require(self._effect_key not in self._completed, "effect already confirmed")
        key = self._reserve(facts, deepcopy(self._action), operation)
        require(opaque(key) and all(r[0] != key for r in self.readbacks), "invalid reservation")
        self.pending = key
        # A completed reservation belongs to reconciliation even if publication
        # was withdrawn before we returned to the trusted sender.
        require(shelf is None or not shelf.revoked, "withdrawn during reservation")
        d.update(action_id=key, delivery="sent", effect="unknown")

    def _step(self, event):
        d = self._open
        require(d and d["seq"] == event["seq"] and d["action"] == event["action"], "wrong guest event")
        stage = event["stage"]
        require(stage == "observed" or event["frame"] == d["frame"], "frame mismatch")
        self.events.append(dict(event))
        if self._record is not None:
            self._record(dict(event))
        if stage in ("pending", "not_sent"):
            # Do not release an outstanding reservation on a transport failure.
            return
        if stage == "prepared":
            require(self._phase == "new", "unexpected preparation")
        elif stage == "dispatching":
            require(self._phase == "prepared" and not self.pending, "duplicate dispatch")
            self._before_input(d)
        elif stage == "confirmed":
            require(self._phase == "dispatching" and self.pending, "missing dispatch")
            d["delivery"] = "confirmed"
        else:
            no_input = d["action"] in ("wait", "done", "infeasible")
            require(
                stage == "observed" and self._phase == ("prepared" if no_input else "confirmed"), "missing delivery"
            )
            d["after"] = event["frame"]
            if not no_input:
                verdict = self._readback(self.pending, d["after"])
                require(type(verdict) is str and verdict in ("ok", "failed"), "unresolved effect")
                d["effect"] = verdict
                self.readbacks.append(
                    [
                        self.pending,
                        d["after"],
                        d["action"],
                        d["binding"],
                        d["offer"] if d["choice"] == "adopted" else None,
                        d["delivery"],
                        verdict,
                    ]
                )
                if verdict == "ok":
                    self._completed.add(self._effect_key)
                self.pending = None
            if self._correction is not None:
                d["rework"] = self._correction(d["seq"])
                require(type(d["rework"]) is bool, "missing correction evidence")
            self.decisions.append(d)
            self._open = self._action = None
        self._phase = stage
