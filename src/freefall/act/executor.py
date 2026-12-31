"""Executor: runs validated commands as OS input (live) or prints them (dry-run)."""

from __future__ import annotations

import asyncio
import sys
from contextlib import suppress
from copy import deepcopy
from dataclasses import dataclass, field
from typing import Callable

from ..clock import SessionClock
from ..commands import ELEMENT_VERBS, Command
from ..safety.killswitch import KillSwitch
from ..types import Frame
from .events import HeldState, InputBatchRejected, OSEvent, plan_events, release_all
from .mapping import Mapping

INPUT_VERBS = {"move", "click", "double", "drag", "scroll", "type", "press", "hold", "release", "wait"}


def type_refusal(n: int, limit: int) -> str | None:
    """Why a type line of `n` characters is refused where one line types at
    most `limit`, else None."""
    if n <= limit:
        return None
    return (
        f"type of {n} characters refused: this computer types at most {limit} characters in one "
        f"type line. Nothing was typed. Split the text into type lines of at most {limit} characters each."
    )


@dataclass
class ExecResult:
    command: Command
    events: list[OSEvent] = field(default_factory=list)
    posted_t: float | None = None  # session time the last OS event was posted
    # A remote client's own clock when it posted the input (its ack's `at`),
    # comparable with frames' `captured`; None for local input.
    posted_client_t: float | None = None
    injected: bool = False
    error: str | None = None
    opened_app: str | None = None
    # What an `open` opened, as the client reports it: app | folder | url | draft.
    opened_kind: str | None = None
    # How a remote client acted (its observed.via: pid-events, ax-press, ...).
    via: str | None = None
    # Only the local bound-input path can prove no backend call was attempted.
    local_post_attempted: bool | None = None


@dataclass(frozen=True, slots=True)
class ReleaseReceipt:
    """One attempted cleanup event. A normal return says nothing about application state."""

    event: OSEvent
    live: bool
    error_type: str | None = None

    @property
    def returned(self) -> bool:
        return self.error_type is None


class Executor:
    def __init__(self, backend, clock: SessionClock, killswitch: KillSwitch | None = None, live: bool = False):
        self.backend = backend
        self.clock = clock
        self.killswitch = killswitch or KillSwitch()
        self.live = live
        self.user_event_count: Callable[[], int] | None = None
        self.held = HeldState()
        # Where the last posted pointer event went, and where the held mouse
        # button went down: release_all lets go there.
        self.pointer: tuple[float, float] | None = None
        self.pressed_at: tuple[float, float] | None = None
        self._release_receipts: tuple[ReleaseReceipt, ...] = ()

    @property
    def release_receipts(self) -> tuple[ReleaseReceipt, ...]:
        """Last nonempty cleanup. A failed batch remains available through shutdown."""
        return self._release_receipts

    @property
    def release_unknown(self) -> tuple[OSEvent, ...]:
        return tuple(r.event for r in self._release_receipts if not r.returned)

    def _record_release(self, event: OSEvent, failure: BaseException | None = None) -> None:
        error_type = type(failure).__name__ if failure is not None else None
        self._release_receipts += (ReleaseReceipt(event, self.live, error_type),)
        if failure is not None:
            self.killswitch.trigger("input release unconfirmed")
            if event.kind in ("mouse_drag", "mouse_up"):
                self.pointer = None
        elif event.x is not None and event.y is not None:
            self.pointer = event.x, event.y

    async def execute(
        self,
        cmd: Command,
        frame: Frame | None,
        *,
        before_click: Callable[[], bool] | None = None,
        before_edit: Callable[[], bool] | None = None,
    ) -> ExecResult:
        res = ExecResult(cmd)
        if before_click is not None or before_edit is not None:
            res.local_post_attempted = False
        if self.release_unknown:
            # A new task or kill switch cannot settle a missing acknowledgement.
            res.error = "input release unconfirmed"
            self.killswitch.trigger(res.error)
            return res
        if before_edit is not None:
            from ..point.bound import safe_number

            allowed = (cmd.verb == "type" and safe_number(cmd.args.get("text"))) or (
                cmd.verb == "press" and cmd.args.get("keys") == ["return"]
            )
            if (
                not allowed
                or before_click is not None
                or not self.live
                or self.held.keys
                or self.held.button
                or not before_edit()
            ):
                res.error = "bound edit invalidated before input"
                return res
        if before_click is not None and (cmd.verb != "click" or not before_click()):
            res.error = "bound click invalidated before input"
            return res
        if cmd.verb in ELEMENT_VERBS:
            # Only a client that sent the element table can act on its ids.
            res.error = "element commands need a client with an element table"
            return res
        if cmd.verb == "open" and self.live:
            # Opening apps and folders is done by the Freefall app client.
            res.error = "open needs the Freefall app client"
            return res
        if cmd.verb == "copy" and self.live:
            res.error = "copy needs the Freefall app client"
            return res
        if cmd.verb not in INPUT_VERBS:
            res.posted_t = self.clock.now()
            return res
        limit = getattr(self.backend, "max_type_chars", None)
        if cmd.verb == "type" and limit is not None:
            # A backend that types one character at a time (Windows, public
            # #1260) takes at most `limit` per line, as the Windows client.
            # The brain refuses such a line first (Brain.refuses) and goes on;
            # this is the backstop for any other caller.
            res.error = type_refusal(len(cmd.args.get("text", "")), limit)
            if res.error:
                return res
        try:
            mapping = Mapping.for_frame(frame) if frame is not None else None
            res.events = plan_events(cmd, mapping, deepcopy(self.held))
        except Exception as exc:
            res.error = str(exc)
            return res
        try:
            await self._post_events(res, before_input=before_edit if before_edit is not None else before_click)
        except BaseException:
            # Even cancellation during cleanup must not replace the original failure.
            with suppress(BaseException):
                self.release_all()
            raise
        if res.error:
            self.release_all()
        res.posted_t = self.clock.now()
        res.injected = self.live and res.error is None
        return res

    async def _post_events(self, res: ExecResult, *, before_input: Callable[[], bool] | None = None) -> None:
        if sys.platform == "win32" and res.command.verb in {"press", "hold"} and not self.killswitch.stopped:
            # Check the whole shortcut first. Pressing and releasing Win alone can open Start.
            from .windows import virtual_key

            # A key Windows cannot press fails the line like a stop does: nothing
            # posted, and the run stops with the reason instead of an error.
            try:
                for ev in res.events:
                    if ev.kind == "key_down":
                        virtual_key(ev.key)
            except ValueError as exc:
                res.error = str(exc)
                return

        prev: OSEvent | None = None
        count = self.user_event_count if self.live and res.command.verb == "type" else None
        before = count() if count is not None else 0
        posted = 0
        for index, ev in enumerate(res.events, 1):
            if self.killswitch.stopped:
                res.error = "stopped by kill switch"
                break
            if ev.kind == "sleep":
                await asyncio.sleep(ev.ms / 1000.0)
                continue
            if self.live and prev is not None and prev.kind == "mouse_move" and ev.kind == "mouse_down":
                await asyncio.sleep(0.015)  # let the target see hover before the press
            if self.killswitch.stopped:
                res.error = "stopped by kill switch"
                break
            # A hover or a previous text chunk can redraw the target. Releases
            # remain possible even after the observation has expired.
            if before_input is not None and ev.kind not in ("mouse_up", "key_up") and not before_input():
                res.error = "bound observation invalidated before input"
                break
            # The guard itself may have observed a stop or performed cleanup.
            if self.killswitch.stopped or self.release_unknown:
                res.error = "stopped by kill switch"
                break
            try:
                if before_input is not None:
                    res.local_post_attempted = True
                self.backend.post(ev)
            except BaseException as exc:
                if ev.kind in ("key_up", "mouse_up") and isinstance(exc, InputBatchRejected):
                    # For a known rejection, leave the held input for one
                    # emergency release. Never repeat the original command.
                    self.killswitch.trigger("input release rejected")
                elif ev.kind in ("key_up", "mouse_up"):
                    # The release itself may have succeeded. Never post it a second
                    # time when the outer exception handler drains other held input.
                    if not self.release_unknown:
                        self._release_receipts = ()
                    self._record_release(ev, exc)
                # A transport failure can lose the acknowledgement after Return
                # already went down. The exception path must still let it go.
                if before_input is not None and ev.kind == "key_down" and ev.key not in self.held.keys:
                    self.held.keys.append(ev.key)
                raise
            posted = index
            if self.live and ev.kind == "unicode":
                # Backends pace each chunk synchronously. Let queued stops run
                # before the next chunk or a following command such as Enter.
                await asyncio.sleep(0)
                if self.killswitch.stopped:
                    res.error = "stopped by kill switch"
                    break
                if count is not None and count() != before:
                    res.error = "typing interrupted by user input"
                    break
            if ev.kind == "key_down" and ev.key not in self.held.keys:
                self.held.keys.append(ev.key)
            elif ev.kind == "key_up" and ev.key in self.held.keys:
                self.held.keys.remove(ev.key)
            elif ev.kind == "mouse_down":
                self.held.button = ev.button
                # `hold mouse` goes down where the last move left the pointer.
                self.pressed_at = (ev.x, ev.y) if ev.x is not None and ev.y is not None else self.pointer
            elif ev.kind == "mouse_up":
                self.held.button = None
                self.pressed_at = None
            if ev.x is not None and ev.y is not None:
                self.pointer = (ev.x, ev.y)
            prev = ev
        if (self.live or before_input is not None) and res.error:
            # The CLI reports these events as posted. Omit the unsent tail.
            del res.events[posted:]

    def release_all(self) -> list[OSEvent]:
        """Let go of every held key and button: Esc twice, a stop, a failed
        line, a lost screen or the end of a run. A held mouse button is
        dragged back to where it went down and let go there, since a button
        fires where it is released. Posts even after the kill switch: it only
        lets go. A `release all` line from the planner is planned like any
        line and lets go where the pointer is. Return only backend calls
        that returned normally. A dry-run backend is a local mirror only."""
        unknown = self.release_unknown
        # The held model describes what still needs an attempt. Preserve lost
        # replies separately, even if another cleanup re-seeds the held model.
        if unknown:
            self.killswitch.trigger("input release unconfirmed")
            self.held.keys[:] = [k for k in self.held.keys if not any(e.key == k for e in unknown)]
            if any(e.kind in ("mouse_drag", "mouse_up") and e.button == self.held.button for e in unknown):
                self.held.button = None
        back = self.pressed_at if self.held.button else None
        self.pressed_at = None
        evs = release_all(self.held)
        if back is not None:
            x, y = back
            evs = [OSEvent("mouse_drag", x, y, button=evs[0].button)] + [
                OSEvent("mouse_up", x, y, button=e.button) if e.kind == "mouse_up" else e for e in evs
            ]
        if evs and not unknown:
            self._release_receipts = ()
        returned = []
        interrupted = None
        for ev in evs:
            try:
                self.backend.post(ev)
            except BaseException as exc:
                self._record_release(ev, exc)
                if not isinstance(exc, Exception) and interrupted is None:
                    interrupted = exc
            else:
                self._record_release(ev)
                returned.append(ev)
        if interrupted is not None:
            raise interrupted
        return returned
