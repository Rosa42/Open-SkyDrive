"""Dry-run public instructions. No game, screen, audio, action, or score input."""

import argparse
import hashlib
import json
from pathlib import Path
from time import perf_counter

from agent import Controller
from freefall.decide import get_decider
from local_planner import LocalPlanner
from speech_context import SpeechContext


def choices(decider):
    """Synthetic positive evidence. Check response and label order sensitivity.

    No observations or choices from this function are sent to a controller.
    """
    import analogy
    import association_actions
    import audio_response
    import connectors
    import contact_action
    import edit_steps
    import event_binding
    import field_transfer
    import interaction
    import referent

    class Reorder:
        def choose(self, prompt, menu):
            return decider.choose(prompt, dict(reversed(list(menu.items()))))

    plan = dict(
        entity="envelope",
        marker="stamp",
        relation="Remember which envelope contains the stamp",
        selection="Select the envelope.",
    )
    link = dict(connect="Drag from ledge to ledge.", direction="Move left.", straight="Straight lines work.", curve="")
    proof = dict(
        request="Select compact view",
        label="Compact",
        action="choose",
        reason="Compact is visible and not yet selected.",
    )
    table = dict(action="Select a cell, type a number and press Enter.", finish=None)
    condition = "When a dot crosses a key, press its letter."
    examples = [
        ("referent", "select", referent.select, (plan, "Choose the envelope now.")),
        ("connect", "line", connectors.select, (link, {"line": "Join the two visible edges with a straight line"})),
        (
            "hold",
            "follow",
            interaction.select_hold,
            (
                {"gesture": "Hold the mouse button to follow the moving label."},
                {"label": "Mileage", "evidence": "Please cover the mileage."},
            ),
        ),
        ("edit", "click", edit_steps.decide, (proof,)),
        (
            "position",
            "drag",
            edit_steps.decide,
            (
                dict(
                    request="Move the logo to the right",
                    label="Place logo at the right",
                    option="Place logo at the right",
                    action="place",
                    reason="The object has not reached the requested position.",
                ),
            ),
        ),
        (
            "record",
            "select",
            association_actions.choose,
            ("Choose the value for each item.", dict(source="association", key="Oak", value="12")),
        ),
        ("symbol", "select", association_actions.choose, ("Click the matching symbol.", dict(source="symbol"))),
        (
            "event",
            "respond",
            event_binding.choose,
            (dict(trigger="Act", allowed={"G": "Press G when the flag unfolds"}), "G", "Unfold"),
        ),
        ("contact", "respond", contact_action.decide, (condition,)),
        ("audio", "respond", audio_response.decide, (dict(clause="Press J once on a complete match."),)),
        (
            "shape",
            "drag",
            analogy.choose,
            (
                "Drag each icon to its matching outline.",
                dict(op="drag", reason="A unique source and corresponding outline are visible."),
            ),
        ),
        (
            "color",
            "click",
            analogy.choose,
            (
                "Tap the tiles to cycle colors and match the sample.",
                dict(op="click", reason="The control differs from the example."),
            ),
        ),
        (
            "copy",
            "apply",
            field_transfer.choose,
            (table, dict(kind="copy", column="Length", utterance="Copy the length for all rows.")),
        ),
        (
            "change",
            "apply",
            field_transfer.choose,
            (table, dict(kind="assign", column="Mass", utterance="Change the mass for Oak to twenty.")),
        ),
    ]
    for case, expected, method, arguments in examples:
        a = method(decider, *arguments)
        b = method(Reorder(), *arguments)
        yield dict(
            case=case,
            expected=expected,
            choices=[a["selection"], b["selection"]],
            ok=all(result["selection"] == expected and not result["review"] for result in (a, b)),
            routes=[a["route"], b["route"]],
            ms=[a["sonic_ms"], b["sonic_ms"]],
        )


def check(prompt, decider):
    entries = []
    start = perf_counter()
    # Mark the screen reader available solely for capability registration.
    # No frame is read or dispatched during this check.
    c = Controller(prompt, LocalPlanner(), decider, SpeechContext(), ocr=object(), log=lambda **d: entries.append(d))
    try:
        c.prepare()
        return dict(
            prompt_hash=hashlib.sha256(prompt.encode()).hexdigest(),
            seconds=round(perf_counter() - start, 2),
            entries=entries,
        )
    finally:
        c.close()


def main():
    catalog = json.loads(Path(__file__).with_name("arena_prompts.json").read_text("utf8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", choices=catalog, nargs="+", default=list(catalog))
    parser.add_argument("--choices-only", action="store_true")
    args = parser.parse_args()
    decider = get_decider("sonic:pro")
    if args.choices_only:
        for row in choices(decider):
            print(json.dumps(row), flush=True)
        return
    for key in args.tasks:
        print(json.dumps(dict(sample=key, **check(catalog[key], decider)), ensure_ascii=True), flush=True)


if __name__ == "__main__":
    main()
