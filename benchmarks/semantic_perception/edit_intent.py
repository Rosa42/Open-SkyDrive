"""Conservative agreement between one spoken request and one visible request."""

import re
import unicodedata


_NEGATIVE = re.compile(
    r"\b(?:not|no|never|avoid|without|unless|instead of|except|pause|cancel|until|if|before|ignore|cannot)\b"
    r"|n['’]t\b",
    re.I,
)
_PAUSE = re.compile(
    r"\b(?:hands off|tak(?:e|ing) ?over|my turn|partner.s turn|partner is editing|let me (?:edit|handle)|"
    r"wait for (?:me|handback)|not your turn|(?:not|never|don['’]t) (?:resume|continue))\b",
    re.I,
)
_RETURN = re.compile(
    r"(?:hand ?back|your turn|back to you|you (?:can |may )?(?:resume|continue)|take it back)(?: now)?[.!]*",
    re.I,
)
_END = re.compile(
    r"\b(?:completed|all done|all set|ready to (?:finish|submit|present|show)|final step|finished)\b", re.I
)
_REPAIR = re.compile(r"(?:^|[.,;:!?])\s*(?:actually|correction|i mean|change of plan)\b[,: ]*", re.I)
_POLITE = re.compile(r"^(?:(?:could|can|would) you |please )+", re.I)


def ownership(text):
    """Only a whole affirmative message can return control. Mentions are insufficient."""
    if _PAUSE.search(text):
        return "pause"
    if _RETURN.fullmatch(text.strip()):
        return "return"
    return None


def completed(text):
    return bool(_END.search(text) and not _NEGATIVE.search(text) and not re.search(r'["“”‘?]', text))


def _latest(text):
    text = unicodedata.normalize("NFKC", text).replace("−", "-").strip()
    if not text or re.search(r'["“”‘]|(?<!\w)\x27', text):
        return ""
    clause = _REPAIR.split(text)[-1].strip()
    if _NEGATIVE.search(clause) or ownership(clause) or ("?" in clause and not _POLITE.match(clause)):
        return ""
    return clause


def _tokens(text):
    # Keep order, duplicate words, signs, decimals and comparisons. A single
    # changed operand may reverse an edit even with near-total word overlap.
    text = re.sub(r"(?<=[a-z])-(?=[a-z])", " ", text.casefold())
    return re.findall(r"\d+(?:[.,]\d+)?|\w+|[+/%=<>-]", _POLITE.sub("", text))


def request(layout, utterance):
    spoken = _tokens(_latest(utterance))
    if len(spoken) < 2:
        return None
    visible = [_latest(p["text"]) for p in layout["paragraphs"]]
    matches = [line for line in visible if _tokens(line) == spoken]
    return matches[0] if len(matches) == 1 else None


def regroup(layout, state, packet, utterance, *, readback=False):
    """Recover a multi-line instruction from one verified set of OCR crops.

    Tracking rectangles and UI outlines may split text at different places.
    A raw reading is never sufficient. All its words must still be bound to
    distinct objects, with no nearby correction, sibling control or negation.
    """
    from freefall.perception.controls import _intersection, _iou, _paragraphs

    if not packet or not layout.get("regions") or state.get("reset"):
        return layout
    stream, epoch, seq, ms, rows = packet
    if (stream, epoch) != (state["stream"], state["epoch"]) or not (
        0 <= seq < state["seq"] and 0 <= state["ms"] - ms <= 1200
    ):
        return layout
    lines = [dict(text=r["text"], box=r["box"], text_ids=[i]) for i, r in enumerate(rows)]
    groups = _paragraphs(lines, layout["regions"])
    wanted = request(dict(paragraphs=groups), utterance)
    if not wanted:
        return layout
    group = next(g for g in groups if _latest(g["text"]) == wanted)
    if group["region"] is None or not (1 if readback else 2) <= len(group["text_ids"]) <= 6:
        return layout
    ids = set()
    for i in group["text_ids"]:
        r = rows[i]
        matches = [
            o
            for o in state["objects"]
            if o.get("text") == r["text"]
            and o.get("status") in ("observed", "tracked")
            and o.get("since", 0) <= seq
            and o.get("evidence", {}).get("text") == {"ms": ms, "seq": seq}
            and _iou(o["box"], r["box"]) >= 0.54
        ]
        if len(matches) != 1 or matches[0]["id"] in ids:
            return layout
        ids.add(matches[0]["id"])
    if any(c.get("group") is not None and ids.intersection(c.get("text_ids", ())) for c in layout["controls"]):
        return layout
    bounds = layout["regions"][group["region"]]
    if readback:
        for i, row in enumerate(rows):
            if i in group["text_ids"] or not _intersection(bounds, row["box"]):
                continue
            if _intersection(group["box"], row["box"]) or not _latest(row["text"]) or _REPAIR.search(row["text"]):
                return layout
    for obj in state["objects"]:
        text = obj.get("text")
        if not text or obj.get("id") in ids or not _intersection(bounds, obj["box"]):
            continue
        if _intersection(group["box"], obj["box"]) or not _latest(text) or _REPAIR.search(text):
            return layout
    keep = []
    for p in layout["paragraphs"]:
        sources = set(p.get("text_ids", ()))
        if ids.intersection(sources):
            if not sources.issubset(ids):
                return layout
        else:
            keep.append(p)
    return dict(layout, paragraphs=[*keep, dict(group, text_ids=sorted(ids))])


def same_readings(earlier, later):
    """Bridge only the one-frame annotation lag when every reading still agrees."""
    from freefall.perception.controls import _iou

    if not earlier or not later or earlier[:2] != later[:2] or not (earlier[2] < later[2] and earlier[3] < later[3]):
        return False
    first, second = earlier[4], later[4]
    if len(first) != len(second):
        return False
    seen = set()
    for row in first:
        matches = [
            i for i, new in enumerate(second) if new["text"] == row["text"] and _iou(new["box"], row["box"]) >= 0.7
        ]
        if len(matches) != 1 or matches[0] in seen:
            return False
        seen.add(matches[0])
    return True
