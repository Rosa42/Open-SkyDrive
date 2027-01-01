"""Read-only adapter for Freefall's Python Session. No wire events or commands."""

from .advice import Advice, Advisor, Facts


def _context(session):
    try:
        mode, target = session.mode, session.target_app
        if (
            session.stopping is not False
            or session.closing is not False
            or session.platform != "windows"
            or mode not in ("dry-run", "guide", "drive", "background")
            or session.capture_mode != "app"
            or not isinstance(target, str)
            or not target.strip()
        ):
            return None
        frame = session.ring.newest()
        after = session.fresh_after
        if frame is not None and session.frame_hold(frame) is None and (after is None or frame.t > after):
            return mode, target, frame
    except (AttributeError, TypeError, ValueError, RuntimeError):
        return None
    return None


def session_ready(session) -> bool:
    """Screen context precondition only. Does not establish identity, freshness or consent."""
    return _context(session) is not None


def suggest(session, advisor: Advisor, effect: str, facts: Facts, *, enabled: bool = False) -> Advice:
    """Call at the host's request boundary after local binding and permission checks."""
    return _query(session, advisor, effect, facts, enabled, False)


def guard_advice(session, advisor: Advisor, effect: str, facts: Facts, *, enabled: bool = False) -> Advice:
    """Independently consult restrictions, e.g. after editing. Never proposes a program."""
    return _query(session, advisor, effect, facts, enabled, True)


def _query(session, advisor, effect, facts, enabled, guards_only):
    if enabled is not True:
        return Advice("HANDOFF", "disabled")
    if type(facts) is not Facts or facts.ledger_clear is not True:
        return Advice("RECONCILE", "unresolved")
    before = _context(session)
    if before is None:
        return Advice("STOP", "session_unavailable")
    result = advisor.guard_advice(effect, facts) if guards_only else advisor.suggest(effect, facts)
    after = _context(session)
    if after is None or before[:2] != after[:2] or before[2] is not after[2]:
        return Advice("STOP", "session_changed")
    return result
