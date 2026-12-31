"""Classify one already resolved control. No selection, input, or permission here."""

from math import isfinite

from .core import Refused, check_patch


def _alignment(stamp, frame):
    if not isinstance(stamp, tuple) or len(stamp) != 2:
        return "invalid"
    seq, taken = stamp
    if type(seq) is not int or type(taken) not in (int, float) or not isfinite(taken):
        return "invalid"
    if seq == frame.seq and taken == frame.taken:
        return "direct"
    if 0 < seq < frame.seq and 0 <= taken < frame.taken:
        return "refresh"
    return "invalid"


def record_control(facts, index, snap, item, *, continuous):
    """Only a valid older source or late publication warrants one extra read."""
    frame = snap.frame
    if (frame.desktop or type(frame.seq) is not int or frame.seq < 1
            or item.source not in ("uia", "ocr") or (item.source == "uia" and not item.key)):
        facts.discard(reason="unbound")
        return "invalid"
    sources = [("uia", snap.uia_capture if snap.uia else None)]
    if item.source == "ocr":
        sources.append(("ocr", snap.ocr_capture if snap.ocr else None))
    late = None
    for origin, stamp in sources:
        state = _alignment(stamp, frame)
        if state == "invalid":
            facts.discard(reason=origin + "_unaligned")
            return "invalid"
        if state == "refresh" and late is None:
            late = origin
    if late:
        if item.source == "ocr":
            ui_seq, ui_time = snap.uia_capture
            text_seq, text_time = snap.ocr_capture
            if ((ui_seq < text_seq) != (ui_time < text_time) or (ui_seq == text_seq) != (ui_time == text_time)):
                facts.discard(reason="ocr_unaligned")
                return "invalid"
        facts.discard(reason=late + "_unaligned")
        return "refresh"
    recorded = facts.record(index=index, origin=item.source, seq=frame.seq, taken=frame.taken, continuous=continuous)
    if recorded is True:
        return "direct"
    return "refresh" if recorded is False else "invalid"


def check_refresh(first, current, item, after):
    """The caller independently resolves the same item and checks any private binding."""
    old, frame = first.frame, current.frame
    if (frame.epoch != old.epoch or frame.seq <= old.seq or not old.taken <= after < frame.taken
            or frame.desktop or old.desktop):
        raise Refused("未取得同一窗口的新画面")
    check_patch(old, frame, item.center, bounds=item.box)
