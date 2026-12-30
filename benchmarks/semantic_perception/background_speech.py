"""Partial speech may veto an independently authorized visual repetition.

No positive instruction, recipient or task vocabulary is supplied here. Scope
is recomputed from the latest complete partial transcript on every revision.
"""

from __future__ import annotations

import re
import unicodedata


_REPAIR = frozenset(
    "but instead actually rather however except unless otherwise correction sorry wait disregard cancel".split()
)
_QUOTED = re.compile(r"""“([^”]+)”|‘([^’]+)’|"([^"]+)"|(?<!\w)'([^']+)'(?!\w)""")
_CLAUSE = re.compile(r"[.!?;:\n。！？；：]+")
_REPORT = re.compile(
    r"\b(?:said|says?|mentioned|mentions?|wrote|writ(?:e|es)|read|repeated|spelled|quoted|pronounced)"
    r" (?:the |a )?(?:word|phrase|term|expression|name) $"
)


def _terms(text):
    text = unicodedata.normalize("NFKC", text).casefold().replace("’", "'")
    text = re.sub(r"\b(\w+)n't\b", r"\1 not", text)
    return tuple(t for t in re.findall(r"\w+", text) if t != "please")


def _occurrences(words, phrase):
    for i in range(len(words) - len(phrase) + 1):
        if words[i : i + len(phrase)] == phrase:
            yield i


def _safe(text, entry):
    trigger = _terms(entry["heard"])
    if len(trigger) < 2:
        return False
    listener = trigger[0]
    hazards = {listener, trigger[1], trigger[-1]}
    exclusions, quotations = [], []
    for raw in entry.get("exclusions", ()):
        parts = _terms(raw)
        if not parts:
            continue
        if _QUOTED.fullmatch(raw.strip()):
            quotations.append(parts)
        elif len(parts) >= 2 and hazards.intersection(parts):
            exclusions.append(parts)

    # Only literal, closed quotes licensed by a binding are excluded. The
    # addressee outside a quote and a subsequent correction remain visible.
    def unquote(match):
        return " ; " if _terms(match.group()) in quotations else match.group()

    cleaned = _QUOTED.sub(unquote, text)
    for clause in _CLAUSE.split(cleaned):
        words = _terms(clause)
        if not words:
            continue
        if _REPAIR.intersection(words) or next(_occurrences(words, ("i", "mean")), None) is not None:
            return False
        if next(_occurrences(words, trigger), None) is not None:
            return False
        covered = set()
        for phrase in exclusions:
            for i in _occurrences(words, phrase):
                covered.update(range(i, i + len(phrase)))
                if i and words[i - 1] == listener and ("not" in phrase or "never" in phrase):
                    covered.add(i - 1)
        # ASR may drop punctuation. Only a metalinguistic introduction plus
        # an explicitly excluded quote licenses a reported word in plain text.
        for phrase in quotations:
            for i in _occurrences(words, phrase):
                if _REPORT.search(" ".join(words[:i]) + " "):
                    covered.update(range(i, i + len(phrase)))
        if any(word in hazards and i not in covered for i, word in enumerate(words)):
            return False
    # The tail of a streaming transcript may be a fragment of a new
    # addressee, verb or correction, including immediately after an exclusion.
    tail = _terms(text)[-1]
    return not any(w != tail and w.startswith(tail) for w in hazards | _REPAIR)


def continuing_visual(speech, bindings):
    """Whether a pending partial permits continuing a previously verified cycle.

    The caller must independently verify the current visual return and the
    original authorization. Never use this result to start a new action.
    """
    if speech.ready or not speech.sentences:
        return False
    latest = speech.sentences[-1]
    if latest.final or not _terms(latest.text):
        return False
    addressed = [e for e in bindings if e.get("heard")]
    return bool(addressed) and all(_safe(latest.text, e) for e in addressed)
