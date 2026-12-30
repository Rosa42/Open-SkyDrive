"""Read a repeated edit/confirm protocol from instructions, then verify state changes.

The caption in a request is not itself an executable control. Completion needs
both a current request and a separate observed control with a selected state.
"""

from __future__ import annotations

import re
from freefall.perception.controls import analyze_controls
from freefall.perception.workarea import analyze_workarea

if __package__:
    from . import placement
else:
    import placement

_VERB = re.compile(r"\b(?:click|tap|select|press|choose)\s+([^\n.!?;,]{1,48}?)\s+after\s+(?:each|every)\s+\w+", re.I)
_NEG = re.compile(r"\b(?:don't|don’t|not|never|avoid|without|unless|instead of|except|pause|cancel)\b", re.I)
_END = re.compile(r"\b(?:click|tap|select|press|choose)\s+([^\n.!?;,]{1,40}?)\s+at\s+the\s+end\b", re.I)
_PAUSE = re.compile(
    r"\b(?:hands off|tak(?:e|ing) ?over|my turn|partner.s turn|partner is editing|let me (?:edit|handle)|wait for (?:me|handback))\b",
    re.I,
)
_RESUME = re.compile(
    r"\b(?:hand ?back|your turn|back to you|you (?:can |may )?(?:resume|continue)|take it back)\b", re.I
)
_COMPLETE = re.compile(
    r"\b(?:completed|all done|all set|ready to (?:finish|submit|present|show)|final step|finished)\b", re.I
)


def words(text):
    return " ".join(re.findall(r"\w+", text.casefold()))


def stated(text, label):
    return bool(words(label)) and " " + words(label) + " " in " " + words(text) + " "


def extract(text):
    clauses = re.split(r"[.!?\n;]", text)
    commits = [m[1].strip() for line in clauses for m in _VERB.finditer(line) if not _NEG.search(line)]
    ends = [m[1].strip() for line in clauses for m in _END.finditer(line) if not _NEG.search(line)]
    if len(commits) != 1 or len(ends) > 1 or len(commits[0].split()) > 5:
        return None
    return dict(confirm=commits[0], finish=ends[0] if ends else "")


def _unique(controls, label):
    matches = [c for c in controls if words(c["text"]) == words(label)]
    if len(matches) != 1 or matches[0]["id"] is None or matches[0]["score"] < 0.65:
        return None
    return matches[0]


def _request(layout, utterance):
    if not utterance or _NEG.search(utterance):
        return None
    said = set(words(utterance).split())
    if len(said) < 2:
        return None
    corroborated = []
    for row in layout["paragraphs"]:
        text = row["text"]
        if _NEG.search(text):
            continue
        seen = set(words(text).split())
        overlap = len(seen & said)
        if overlap >= 2 and overlap / max(len(seen), len(said)) >= 0.75:
            corroborated.append(text)
    return corroborated[0] if len(corroborated) == 1 else None


def propose(layout, plan, sentence):
    """Turn an unambiguous, active instruction into one edit or its confirmation."""
    controls = layout["controls"]
    if any(_PAUSE.search(p["text"]) for p in layout["paragraphs"]):
        return None
    confirmation = _unique(controls, plan["confirm"])
    if not confirmation or not sentence or not sentence.final:
        return None
    request = _request(layout, sentence.text)
    if not request:
        return None
    named = [
        o
        for o in controls
        if o["group"] is not None and o["text"] and stated(request, o["text"]) and stated(sentence.text, o["text"])
    ]
    if len(named) != 1:
        return None
    choice = _unique(controls, named[0]["text"])
    if not choice or choice["selected"] is None:
        return None
    if choice["selected"]:
        action, target = "confirm", confirmation
        reason = f"The requested option {choice['text']} is visibly selected. Confirm the completed change."
    else:
        action, target = "choose", choice
        reason = f"The requested option {choice['text']} is visible in a control group and is not selected."
    return dict(
        uid=sentence.id,
        request=request,
        option=choice["text"],
        action=action,
        reason=reason,
        label=target["text"],
        box=target["box"],
        target=target["id"],
    )


def placement_proposal(layout, plan, sentence, image, state):
    request = _request(layout, sentence.text)
    commit = _unique(layout["controls"], plan["confirm"])
    if not request or not commit or any(_PAUSE.search(p["text"]) for p in layout["paragraphs"]):
        return None
    area = analyze_workarea(image, state)
    observed = placement.place(plan["placement"], request, area)
    if not observed:
        return None
    item = dict(uid=sentence.id, request=request, option=observed["option"], reason=observed["reason"])
    if observed["satisfied"]:
        return dict(item, action="confirm", label=commit["text"], target=commit["id"], box=commit["box"])
    pt = observed["points"][0]
    elements = [
        o
        for o in area["elements"]
        if o["draggable"] and o["box"][0] <= pt[0] < o["box"][2] and o["box"][1] <= pt[1] < o["box"][3]
    ]
    if len(elements) != 1:
        return None
    return dict(
        item,
        action="place",
        label=observed["option"],
        target=elements[0]["id"],
        box=elements[0]["box"],
        points=observed["points"],
    )


def decide(decider, proposal):
    menu = {
        "click": "Click "
        + proposal["label"]
        + " to "
        + ("confirm the requested change" if proposal["action"] == "confirm" else "select the requested option"),
        "wait": "Wait if the intended option is unclear or another participant has control",
    }
    if proposal["action"] == "place":
        menu.pop("click")
        menu["drag"] = "Drag the unique visible object as requested. " + proposal["option"]
    if proposal["action"] == "finish":
        menu["click"] = "Click " + proposal["label"] + " to finish the completed work"
    evidence = "Request: " + proposal["request"] + "\n" + proposal["reason"] + "\nCurrent control: " + proposal["label"]
    answer = decider.choose(evidence, menu)
    return dict(
        menu=menu,
        selection=answer.choice,
        review=answer.needs_review,
        confidence=answer.confidence,
        route=answer.route,
        sonic_ms=round(answer.latency_ms, 2),
    )


class Edits:
    def __init__(self, plan, log):
        self.plan = plan
        self.log = log
        self.previous = None
        self.last_seq = None
        self.sent = set()
        self.done = set()
        self.paused = False
        self.checked_voice = None
        self.finished = set()

    def observe(self, image, state, speech):
        status = " ".join(o.get("text", "") for o in state["objects"] if o.get("text"))
        if speech.sentences and speech.sentences[-1].final and speech.sentences[-1].id != self.checked_voice:
            status += " " + speech.sentences[-1].text
            self.checked_voice = speech.sentences[-1].id
        if _PAUSE.search(status):
            self.paused = True
            if speech.sentences:
                self.done.add(speech.sentences[-1].id)
        elif _RESUME.search(status):
            self.paused = False
        if (
            self.paused
            or not speech.ready
            or not speech.sentences
            or state["phase"] == "baseline"
            or state.get("reset")
        ):
            self.previous = None
            return None
        sentence = speech.sentences[-1]
        final = self.plan.get("finish")
        if (
            final
            and any(x[1] == "confirm" for x in self.sent)
            and stated(status, final)
            and _COMPLETE.search(status)
            and sentence.id not in self.finished
        ):
            layout = analyze_controls(image, state["objects"])
            control = _unique(layout["controls"], final)
            if control and not _unique(layout["controls"], self.plan["confirm"]):
                return dict(
                    uid=sentence.id,
                    request=final,
                    option=final,
                    action="finish",
                    label=control["text"],
                    reason="The final control and completion message are visible.",
                    target=control["id"],
                    box=control["box"],
                )
        if sentence.id in self.done or not sentence.final or not 0 <= state["ms"] - sentence.end_ms <= 25000:
            self.previous = None
            return None
        layout = analyze_controls(image, state["objects"])
        proposal = propose(layout, self.plan, sentence)
        if not proposal and self.plan.get("placement"):
            proposal = placement_proposal(layout, self.plan, sentence, image, state)
        key = None
        if proposal:
            key = tuple(proposal[k] for k in ("uid", "request", "option", "action", "label")) + (
                tuple(proposal["box"]),
                tuple(map(tuple, proposal.get("points", []))),
            )
        stable = key and key == self.previous and self.last_seq == state["seq"] - 1
        if self.previous != key:
            self.log(
                event="edit_evidence",
                seq=state["seq"],
                proposal=proposal,
                controls=[(o["id"], o["text"], o["selected"]) for o in layout["controls"]],
                text=[o["text"] for o in layout["paragraphs"]],
            )
        self.previous = key
        self.last_seq = state["seq"]
        if not stable or (sentence.id, proposal["action"]) in self.sent:
            return None
        return proposal

    def receipt(self, proposal):
        self.sent.add((proposal["uid"], proposal["action"]))
        if proposal["action"] == "confirm":
            self.done.add(proposal["uid"])
        if proposal["action"] == "finish":
            self.finished.add(proposal["uid"])
