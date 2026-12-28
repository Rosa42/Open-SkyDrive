"""Advance a repair from registered adapters only. No commands are parsed from issue text."""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import hashlib
import json
from uuid import uuid4

from .repair import Receipt, RepairJournal, Scope, State
from .repair_git import Checkout, Unconfirmed


@dataclass(frozen=True)
class Ticket:
    repo: str
    issue: str
    revision: str
    title: str = field(repr=False)
    body: str = field(repr=False)
    open: bool = True


@dataclass(frozen=True)
class Build:
    suite: str
    head: str
    id: str
    sequence: int
    status: str


@dataclass(frozen=True)
class Draft:
    number: str
    repo: str
    branch: str
    target: str
    head: str
    marker: str
    open: bool = True
    draft: bool = True


def marker(scope: Scope, state: State):
    data = json.dumps([asdict(scope), state.base, state.head, state.build, state.sequence], sort_keys=True)
    return "<!-- freefall:" + hashlib.sha256(data.encode()).hexdigest() + " -->"


def require(condition):
    if not condition:
        raise Unconfirmed("evidence missing, stale or outside the approved scope")


@dataclass(frozen=True)
class Pilot:
    journal: RepairJournal
    scope: Scope
    checkout: Checkout
    forge: object

    def state(self):
        try:
            require(self.journal.registered(self.scope.run) == self.scope)
            return self.journal.read(self.scope.run)
        except KeyError:
            raise Unconfirmed("unknown repair run") from None

    def _event(self, kind, *, proof=None, **fields):
        if proof:
            fields.update(head=proof.head, build=proof.build, sequence=proof.sequence, version=proof.version)
        return self.journal.apply(self.scope, Receipt(uuid4().hex, kind, **fields))

    def _ticket(self):
        s = self.scope
        ticket = self.forge.issue(s)
        require(
            isinstance(ticket, Ticket)
            and ticket.open is True
            and (ticket.repo, ticket.issue, ticket.revision) == (s.repo, s.issue, s.revision)
        )
        return ticket

    def start(self, agent):
        state = self.state()
        if state.phase not in ("FETCH", "PREPARE"):
            return state
        ticket = self._ticket()
        if state.phase == "FETCH":
            self._event("ticket.loaded")
        result = self.checkout.reconcile(self.journal, self.scope)
        if result and result.intent == "start_agent":
            require(self.state() == result.state and self.checkout.head(self.scope) == result.state.base)
            agent(self.scope, ticket, self.checkout)
        return self.state()

    def finish(self, session, turn):
        require((session, turn) == (self.scope.session, self.scope.turn))
        if self.state().phase == "WAIT_AGENT":
            self._event("agent.finished")
        if self.state().phase == "CHECK_DIFF":
            self.checkout.reconcile(self.journal, self.scope)
        return self.state()

    def _observe(self, state):
        self.checkout.reconcile(self.journal, self.scope)
        require(self.state() == state)
        build = self.forge.ci(self.scope, state.head)
        require(
            isinstance(build, Build)
            and build.suite == self.scope.suite
            and build.head == state.head
            and type(build.sequence) is int
            and build.sequence > 0
            and isinstance(build.id, str)
            and build.id.strip()
            and build.status in ("started", "pass", "fail")
        )
        if (build.id, build.sequence, "ci." + build.status) != (state.build, state.sequence, state.check):
            self._event("ci." + build.status, head=build.head, build=build.id, sequence=build.sequence)
        return build

    def poll(self):
        state = self.state()
        if state.phase in ("TEST", "REVIEW", "CHECK_REMOTE", "RECONCILE"):
            self._observe(state)
        return self.state()

    def _fresh(self, state):
        self._ticket()
        require(self.forge.refs(self.scope) == (state.head, state.base))
        build = self._observe(state)
        require(
            self.state() == state
            and build.status == "pass"
            and (build.id, build.sequence) == (state.build, state.sequence)
            and state.check == "ci.pass"
            and not state.hold
        )
        require(self.checkout.head(self.scope) == state.head)

    def approve(self, version, *, approved=False):
        state = self.state()
        require(approved is True and type(version) is int and version == state.version and state.phase == "REVIEW")
        self._fresh(state)
        return self._event("user.approved", proof=state).state

    def sync(self, *, allow_create=False):
        state = self.state()
        if state.phase not in ("CHECK_REMOTE", "RECONCILE"):
            return state
        s = self.scope
        tag = marker(s, state)
        matches = self.forge.find(s)
        require(type(matches) is list and len(matches) <= 1)
        if matches:
            pr = matches[0]
            require(
                isinstance(pr, Draft)
                and pr.open is True
                and pr.draft is True
                and isinstance(pr.number, str)
                and pr.number.isdecimal()
                and int(pr.number) > 0
                and pr == Draft(pr.number, s.repo, s.branch, s.target, state.head, tag)
                and (not state.pr or state.pr == pr.number)
            )
            if not state.hold:
                self._fresh(state)
            return self._event("forge.verified", proof=state, pr=pr.number).state
        if state.phase != "CHECK_REMOTE" or allow_create is not True:
            return state
        self._fresh(state)
        claim = self._event("forge.absent", proof=state)
        if claim.intent == "create_draft":
            # An uncertain send consumes the claim. Only a read can resolve it.
            require(self.forge.find(s) == [])
            self._fresh(claim.state)
            require(self.state() == claim.state)
            number = self.forge.create(s, state.head, tag)
            require(isinstance(number, str) and number.isdecimal() and int(number) > 0)
            self._event("forge.ack", proof=claim.state, pr=number)
        return self.state()
