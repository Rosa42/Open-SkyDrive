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
