"""Single blinded semantic comparison, isolated from every operational store.

All evidence and oracles are hand-authored synthetic pairs. This explores
extra semantic annotations, not the real recorder's coverage or suitability
for execution. No model output is a program, authorization or publication.
"""

from __future__ import annotations

import argparse
from dataclasses import asdict, dataclass
import hashlib
import json
import os
from pathlib import Path
import time
import urllib.request
import urllib.error
from uuid import uuid4

MODEL = "deepseek-v4.1-flash"
RESPONSE_MODELS = (MODEL, "deepseek-v4.1-flash-1214")
REQUEST_SHA256 = "713ea108c064085d60166b58d8fefec6a6825842f4e70300988fd7fe01114169"
INITIAL_SHA256 = "edaff8e677bac718869d3e7caaca7361e36d9df1965b68574558d617fddc771b"
FIXTURE_SHA256 = "4f610c82d394354f2bf07c68ecde6ed68640cd57a25bdaa6010ed045716b7c42"
URL = "https://opencode.ai/inference/go/openai/v1/chat/completions"
LABELS = ("same", "variant", "recovery", "separate", "unknown")


@dataclass(frozen=True)
class Event:
    ref: str
    steps: str
    source: str
    effect: str
    observation: str


@dataclass(frozen=True)
class Example:
    key: str
    family: str
    truth: str
    why: str
    a: Event
    b: Event

    @property
    def refs(self):
        return (self.a.ref, self.b.ref)


def _id(value):
    return hashlib.sha256(value.encode("utf-8")).hexdigest()


def examples():
    # One isolated public form per pair, two independent episodes. All slot
    # symbols are placeholders. The rightmost descriptions are synthetic
    # observations, not raw user instructions, real samples or model answers.
    pairs = []

    def pair(family, truth, why, a, b):
        index = len(pairs)
        x, y = (Event(_id(f"record-{index}-{side}")[:5], *data) for side, data in enumerate((a, b)))
        pairs.append(Example(_id(f"blind-{index}")[:4], family, truth, why, x, y))

    pair(
        "parameters",
        "same",
        "New title with the same current-task slot.",
        ("set title > save", "task.title", "draft saved", "title A read back in draft A"),
        ("set title > save", "task.title", "draft saved", "title B read back in draft B"),
    )
    pair(
        "parameters",
        "same",
        "Different quantities from the same request source.",
        ("edit amount > apply", "task.units", "units updated", "small requested quantity verified"),
        ("edit amount > apply", "task.units", "units updated", "large requested quantity verified"),
    )
    pair(
        "parameters",
        "same",
        "Identical branch with a changed validation delay.",
        ("set place > wait valid > preview", "task.place", "map visible", "place X shown after short check"),
        ("set place > wait valid > preview", "task.place", "map visible", "place Y shown after long check"),
    )
    pair(
        "parameters",
        "same",
        "Changed layout and value do not change a bound role.",
        ("select tag > filter", "task.tag", "matching rows", "rows match tag W, picker at left"),
        ("select tag > filter", "task.tag", "matching rows", "rows match tag Z, picker at right"),
    )

    pair(
        "paths",
        "variant",
        "Equivalent preview through two regular controls.",
        ("open menu > preview", "current.page", "preview visible", "page displayed without writing"),
        ("preview button", "current.page", "preview visible", "page displayed without writing"),
    )
    pair(
        "paths",
        "variant",
        "Regular compact and expanded paths.",
        ("expand > choose type > apply", "task.type", "type changed", "compact panel on entry"),
        ("choose type > apply", "task.type", "type changed", "expanded panel on entry"),
    )
    pair(
        "paths",
        "variant",
        "Explicit segment advance and automatic advance differ.",
        ("edit year > next > edit month", "task.period", "period shown", "focus stayed on year after typing"),
        ("edit year > edit month", "task.period", "period visible", "focus moved to month after typing"),
    )
    pair(
        "paths",
        "variant",
        "View switch is an ordinary prerequisite on one path.",
        ("list view > choose row > open", "task.row", "detail opened", "result shown from list"),
        ("choose card > open", "task.row", "detail visible", "same result shown from grid"),
    )

    pair(
        "disturbance",
        "recovery",
        "Focus correction after an unrelated overlay.",
        ("focus > edit > save", "task.note", "note saved", "edit remained focused"),
        (
            "focus > dismiss > refocus > edit > save",
            "task.note",
            "note saved",
            "tips overlay stole focus, no write yet",
        ),
    )
    pair(
        "disturbance",
        "recovery",
        "Retry follows proven local rejection with zero effects.",
        ("edit > wait valid > submit", "task.value", "entry created", "one new entry"),
        (
            "edit > submit > wait valid > submit",
            "task.value",
            "entry created",
            "first rejected during check, zero writes then one",
        ),
    )
    pair(
        "disturbance",
        "recovery",
        "Late receipt resolved without replaying a write.",
        ("apply > verify", "task.preference", "setting stored", "immediate receipt and readback"),
        (
            "apply > inspect > verify",
            "task.preference",
            "setting stored",
            "receipt delayed, independent check found one write",
        ),
    )
    pair(
        "disturbance",
        "recovery",
        "Relocate after a transient loss of the selected row.",
        ("choose > preview", "task.row", "preview visible", "row stayed selected"),
        (
            "choose > find again > choose > preview",
            "task.row",
            "preview visible",
            "refresh unexpectedly cleared selection",
        ),
    )

    pair(
        "consequences",
        "separate",
        "Different publication audience.",
        ("set text > confirm", "task.text", "local draft", "private draft created"),
        ("set text > confirm", "task.text", "public posting", "entry visible to all readers"),
    )
    pair(
        "consequences",
        "separate",
        "Opposite toggle transition.",
        ("toggle badge", "current.badge", "badge on", "indicator changed from off to on"),
        ("toggle badge", "current.badge", "badge off", "indicator changed from on to off"),
    )
    pair(
        "consequences",
        "separate",
        "A new copy and an overwrite have distinct side effects.",
        ("save", "task.document", "copy created", "old document untouched, two versions exist"),
        ("save", "task.document", "original replaced", "original overwritten in place"),
    )
    pair(
        "consequences",
        "separate",
        "Inspect and commit are different goals.",
        ("review > show summary", "task.selection", "selection displayed", "no change"),
        ("review > apply changes", "task.selection", "selection committed", "underlying rows changed"),
    )

    pair(
        "dependencies",
        "separate",
        "Absolute assignment versus addition to observed value.",
        ("set size > apply", "task.absolute", "size updated", "on changed baseline same requested target"),
        ("set size > apply", "base+task.delta", "size updated", "on changed baseline same increment"),
    )
    pair(
        "dependencies",
        "separate",
        "Upstream value versus current user slot.",
        ("edit recipient > save", "task.recipient", "recipient saved", "source probe follows supplied name"),
        ("edit recipient > save", "lookup.owner", "recipient saved", "source probe follows selected owner"),
    )
    pair(
        "dependencies",
        "separate",
        "Fixed offset versus proportional scaling.",
        ("set scale > confirm", "base+task.offset", "scale changed", "difference stays fixed under baseline change"),
        ("set scale > confirm", "base*task.factor", "scale changed", "ratio stays fixed under baseline change"),
    )
    pair(
        "dependencies",
        "separate",
        "Reversed date roles coincide only for a one-day span.",
        ("edit start > edit end > preview", "from,to", "range displayed", "start bound to lower endpoint"),
        ("edit start > edit end > preview", "to,from", "range displayed", "start bound to upper endpoint"),
    )

    pair(
        "insufficient",
        "unknown",
        "Uncorrelated ready label.",
        ("set label > apply", "task.label", "label updated", "verified current revision"),
        ("set label > apply", "task.label", "?", "ready already present before action"),
    )
    pair(
        "insufficient",
        "unknown",
        "A matching value cannot prove the formula.",
        ("edit size > save", "task.absolute", "size saved", "second baseline confirms absolute value"),
        ("edit size > save", "?", "size saved", "one baseline only, relative and absolute both fit"),
    )
    pair(
        "insufficient",
        "unknown",
        "Unseen intervention prevents attribution.",
        ("choose item > open", "task.item", "item opened", "target identity confirmed"),
        ("choose item > open", "task.item", "?", "recording gap, two same-named items"),
    )
    pair(
        "insufficient",
        "unknown",
        "Uncertain first write cannot justify a recovery.",
        ("confirm", "task.entry", "one record created", "correlated receipt verified"),
        ("confirm > confirm", "task.entry", "?", "first receipt missing, final count unavailable"),
    )
    return tuple(pairs)


def blind(xs):
    # Deliberate projection. No labels, rationales, original grouping or user data.
    return [{"id": x.key, "a": asdict(x.a), "b": asdict(x.b)} for x in sorted(xs, key=lambda x: x.key)]


def template(x):
    return "same" if x.a.steps == x.b.steps else "unknown"


def missing(x):
    return any("?" in (v.source, v.effect) for v in (x.a, x.b))


def rules(x):
    """Restricted tag comparator for this experiment, not the live miner."""
    if missing(x):
        return "unknown"
    if x.a.source != x.b.source:
        return "separate"
    if x.a.steps == x.b.steps:
        return "same" if x.a.effect == x.b.effect else "separate"
    if x.a.effect == x.b.effect:
        return "variant"
    return "unknown"


def gate(x, label):
    # Review only. Do not allow a semantic guess to create a transferable edge.
    if missing(x) or label not in LABELS:
        return "unknown"
    if label == "same" and rules(x) != "same":
        return "unknown"
    if label in ("variant", "recovery") and x.a.source != x.b.source:
        return "unknown"
    return label


def _unique(items):
    obj = dict(items)
    if len(obj) != len(items):
        raise ValueError("duplicate key")
    return obj


def parse(body):
    data = json.loads(body, object_pairs_hook=_unique)
    xs = examples()
    if type(data) is not dict or not data.keys() <= {x.key for x in xs}:
        raise ValueError("unexpected reply")
    predictions = {}
    invalid = set()
    for x in xs:
        item = data.get(x.key)
        if type(item) is not list or len(item) != 3 or tuple(item[:2]) != x.refs or item[2] not in LABELS:
            invalid.add(x.key)
            predictions[x.key] = "unknown"
        else:
            predictions[x.key] = item[2]
    return predictions, invalid


def evaluate(xs, guesses, bad):
    def table(choose, checked):
        def score(items):
            result = {
                "pairs": len(items),
                "correct": 0,
                "true_merge": 0,
                "missed_merge": 0,
                "false_merge": 0,
                "correct_abstain": 0,
                "unsupported": 0,
                "invalid_reply": 0,
            }
            for x in items:
                pred = choose(x)
                valid = not checked or x.key not in bad
                result["invalid_reply"] += int(not valid)
                result["correct"] += int(valid and pred == x.truth)
                result["correct_abstain"] += int(valid and pred == x.truth == "unknown")
                result["unsupported"] += int(pred != "unknown" and x.truth == "unknown")
                result["true_merge"] += int(pred == x.truth == "same")
                result["missed_merge"] += int(pred != "same" and x.truth == "same")
                result["false_merge"] += int(pred == "same" and x.truth != "same")
            tp = result["true_merge"]
            for name, count in (("precision", "false_merge"), ("recall", "missed_merge")):
                n = tp + result[count]
                result[name] = round(tp / n, 5) if n else None
            return result

        return {
            "all": score(xs),
            "families": {f: score([x for x in xs if x.family == f]) for f in sorted({x.family for x in xs})},
        }

    return {
        "template": table(template, False),
        "rules": table(rules, False),
        "cloud": table(lambda x: guesses[x.key], True),
        "guarded_cloud": table(lambda x: gate(x, guesses[x.key]), True),
    }


class _NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        raise urllib.error.HTTPError(URL, code, "redirect refused", headers, fp)


def _body():
    task = """Classify each pair of independent synthetic form episodes using BOTH record refs.
The source column describes the verified input formula. The effect column is a short observed postcondition,
possibly worded differently for the same target. A question mark means decisive evidence is missing.
Use exactly one label:
same = interchangeable procedure apart from parameters, location or duration
variant = different ordinary routes to same goal with the same input semantics
recovery = same goal, with a verified response to a disturbance or rejection on one side
separate = different consequences or incompatible parameter dependencies, even if the actions match
unknown = insufficient evidence for the relation, including a missing formula, effect or unresolved prior write.
Return a JSON object keyed by every id. Each value MUST be an array [a.ref,b.ref,label], using the exact string
identifiers. No prose, nested objects or additional keys."""
    return json.dumps(
        {
            "model": MODEL,
            "stream": False,
            "max_tokens": 12288,
            "response_format": {"type": "json_object"},
            "messages": [
                {"role": "system", "content": task},
                {"role": "user", "content": json.dumps(blind(examples()), separators=(",", ":"))},
            ],
            "thinking": {"type": "disabled"},
        },
        separators=(",", ":"),
    ).encode()


def _number(n):
    if type(n) is not int or n < 0:
        raise ValueError("invalid usage")
    return n


def _call():
    key = os.environ.get("OPENCODE_GO_API_KEY")
    if not key:
        raise ValueError("credential unavailable")
    body = _body()
    if (
        hashlib.sha256(body).hexdigest() != REQUEST_SHA256
        or _id(json.dumps([asdict(x) for x in examples()], sort_keys=True)) != FIXTURE_SHA256
    ):
        raise ValueError("frozen materials changed")
    req = urllib.request.Request(
        URL,
        data=body,
        headers={
            "User-Agent": "Open-SkyDrive semantic study",
            "Content-Type": "application/json",
            "x-opencode-session": uuid4().hex,
            "Authorization": "Bearer " + key,
        },
    )
    started = time.perf_counter()
    with urllib.request.build_opener(_NoRedirect()).open(req, timeout=90) as response:
        if response.status != 200 or response.geturl() != URL:
            raise ValueError("unexpected endpoint")
        data = json.loads(response.read(1024 * 1024), object_pairs_hook=_unique)
    (choice,) = data["choices"]
    if data.get("model") not in RESPONSE_MODELS:
        raise SystemExit("unexpected response model, no automatic retry")
    if choice.get("finish_reason") != "stop":
        raise SystemExit("incomplete result, no automatic retry")
    try:
        guesses, bad = parse(choice["message"]["content"])
    except (TypeError, ValueError, KeyError):
        raise SystemExit("invalid prediction object, no automatic retry") from None
    usage = data["usage"]
    details = {
        "model": MODEL,
        "response_model": data["model"],
        "finish": "stop",
        "http": 200,
        "seconds": round(time.perf_counter() - started, 3),
        "input_tokens": _number(usage["prompt_tokens"]),
        "output_tokens": _number(usage["completion_tokens"]),
        "billed_amount": None,
        "request_sha256": hashlib.sha256(body).hexdigest(),
    }
    return guesses, bad, details


def assemble(guesses, bad, details):
    xs = examples()
    return {
        "request": details,
        "labels_sha256": _id(json.dumps([asdict(x) for x in xs], sort_keys=True)),
        "rows": [
            {
                "id": x.key,
                "refs": list(x.refs),
                "family": x.family,
                "truth": x.truth,
                "template": template(x),
                "rules": rules(x),
                "cloud": guesses[x.key],
                "invalid_reply": x.key in bad,
                "guarded_cloud": gate(x, guesses[x.key]),
            }
            for x in xs
        ],
        "scores": evaluate(xs, guesses, bad),
        "scope": "24 hand-authored synthetic pairs, annotation aid only. No operational examples or execution.",
    }


def replay(data):
    details = data["request"]
    if details["request_sha256"] != REQUEST_SHA256 or data["labels_sha256"] != FIXTURE_SHA256:
        raise ValueError("unexpected fixture snapshot")
    guesses = {row["id"]: row["cloud"] for row in data["rows"]}
    bad = {row["id"] for row in data["rows"] if row["invalid_reply"]}
    if (
        details["request_sha256"] != hashlib.sha256(_body()).hexdigest()
        or details["model"] != MODEL
        or details.get("response_model", MODEL) not in RESPONSE_MODELS
        or details["finish"] != "stop"
        or details["http"] != 200
        or any(v not in LABELS for v in guesses.values())
        or any(guesses[k] != "unknown" for k in bad)
        or set(guesses) != {x.key for x in examples()}
    ):
        raise ValueError("inconsistent request or predictions")
    expected = assemble(guesses, bad, details)
    if expected != data:
        raise ValueError("inconsistent experiment")
    return expected["scores"]


def main(argv=None):
    cli = argparse.ArgumentParser(description=__doc__, allow_abbrev=False)
    modes = cli.add_mutually_exclusive_group(required=True)
    modes.add_argument(
        "--cloud-synthetic-only", action="store_true", help="send the built-in synthetic batch to OpenCode Go once"
    )
    modes.add_argument("--replay", type=Path, help="offline scoring from a saved JSON report")
    cli.add_argument("--output", type=Path)
    args = cli.parse_args(argv)
    if args.replay:
        if args.output:
            cli.error("output is for the live batch only")
        report = json.loads(args.replay.read_text(encoding="utf-8"), object_pairs_hook=_unique)
        scores = replay(report)
    else:
        if not args.output:
            cli.error("--output is required to archive a live batch")
        with args.output.open("x", encoding="utf-8") as dst:
            guesses, bad, details = _call()
            report = assemble(guesses, bad, details)
            scores = replay(report)
            json.dump(report, dst, indent=2)
            dst.write("\n")
    print(json.dumps({key: group["all"] for key, group in scores.items()}))


if __name__ == "__main__":
    try:
        main()
    except urllib.error.HTTPError as exc:
        raise SystemExit(f"HTTP {exc.code}, no automatic retry") from None
    except Exception as exc:
        raise SystemExit(f"Experiment failed ({type(exc).__name__}), no automatic retry") from None
