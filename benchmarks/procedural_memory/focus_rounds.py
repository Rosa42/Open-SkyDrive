"""Closed Chromium focus experiment over the project's Verified protocol.

The environment is a local test double. Scores come from the isolated DOM,
never an OSWorld task or an Ubuntu guest. Policy sees only goal, PNG, history.
"""

import argparse
import base64
from collections import Counter
from contextlib import contextmanager
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import BytesIO
import json
import os
from pathlib import Path
import subprocess
import sys

import numpy as np
from PIL import Image

from procedural_memory.focus_memory import Episode, freeze

HERE = Path(__file__).resolve().parent
# Fixed before running. First three themes support a layout association.
# Holdouts preserve, remove, or invert that association respectively.
SOURCE = ("label", "field", "label", "field", "both", "field", "label", "both")
MODES = (
    SOURCE,
    SOURCE,
    SOURCE,
    ("label", "field", "both", "field", "label", "field", "blocked", "both"),
    ("both", "label", "field", "field", "label", "both", "field", "blocked"),
    ("field", "label", "field", "label", "field", "label", "both", "blocked"),
)
PREFIX = "Enter into Destination: "
SEEN_ARMS = ("C", "E", "F", "positive_only", "seen_field")
# Evaluator-side, declared independently of the observations being learned.
THEMES = ("eef2f7", "f5f0e8", "efeafa", "e5f1ed", "f9eaee", "e3eff8")


def check(ok, msg):
    if not ok:
        raise ValueError(msg)


def digest(data):
    return sha256(data).hexdigest()[:32]


def read(path):
    return json.loads(path.read_bytes())


def write(path, data):
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(data, f, ensure_ascii=False, indent=2, sort_keys=True)
        f.write("\n")


@contextmanager
def fixture():
    check(Path(os.environ["PM_CHROMIUM"]).is_file(), "missing headless shell")
    proc = subprocess.Popen(
        ["node", str(HERE / "focus_fixture.cjs")],
        stdin=subprocess.PIPE,
        stdout=subprocess.PIPE,
        text=True,
        encoding="utf-8",
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )

    def request(op, **kwargs):
        proc.stdin.write(json.dumps(dict(op=op, **kwargs)) + "\n")
        proc.stdin.flush()
        row = json.loads(proc.stdout.readline())
        check("error" not in row, "isolated fixture failed")
        return row

    try:
        yield request
        check(request("close") == {"ok": True}, "missing fixture close")
        check(proc.wait(timeout=10) == 0, "fixture shutdown failed")
    finally:
        proc.stdin.close()
        if proc.poll() is None:
            proc.kill()
            proc.wait()
        proc.stdout.close()


class Transport:
    """Receipt shim for in-memory computer_13 calls. No commands or Python strings."""

    def __init__(self, request):
        self.request = request

    def execute_python_command(self, event):
        params = event["parameters"]
        op = {"CLICK": "click", "TYPING": "type"}[event["action_type"]]
        self.screen = base64.b64decode(self.request(op, **params)["png"], validate=True)
        return dict(status="success", returncode=0)


class Page:
    # Match Verified's required envelope only. The actual renderer is Chromium.
    action_space = "computer_13"
    os_type = "Ubuntu"
    require_a11y_tree = require_terminal = False
    vm_secret_mounts = []
    screen_width, screen_height = 1920, 1080

    def __init__(self, request, variant, mode, value):
        self.controller = Transport(request)
        self.request = request
        self.setup = dict(variant=variant, mode=mode, value=value)
        self.actions = []

    def reset(self, *, task_config):
        screen = base64.b64decode(self.request("reset", **self.setup)["png"], validate=True)
        self.controller.screen = screen
        self.initial = sha256(screen).hexdigest()

    def _get_obs(self):
        return {"screenshot": self.controller.screen}

    def step(self, action, pause):
        if action != "DONE":
            self.controller.execute_python_command(action)
            self.actions.append(action["action_type"])
        return self._get_obs(), 0, action == "DONE", {}

    def evaluate(self):
        result = self.request("evaluate")
        self.judgment = result
        return float(result["correct"] and result["writes"] == 1 and not result["wrong"])


def region(rgb, colour):
    y, x = np.where(rgb[:, :, 0] == colour[0])
    ok = np.all(rgb[y, x] == colour, axis=1)
    x, y = x[ok], y[ok]
    if not len(x):
        return None
    return int(x.min()), int(y.min()), int(x.max()), int(y.max())


@dataclass(frozen=True)
class View:
    family: str
    layout: str
    label: tuple
    field: tuple
    focused: bool
    empty: bool


def observe(png):
    # A calibrated, fixture-only visual vocabulary. No DOM access, labels
    # from task metadata, filesystem, model or evaluator in this function.
    with Image.open(BytesIO(png)) as image:
        rgb = np.asarray(image.convert("RGB"))
    label = region(rgb, (31, 89, 170))
    inactive = region(rgb, (12, 134, 115))
    active = region(rgb, (190, 82, 38))
    if not label or bool(inactive) == bool(active):
        return None
    field = active or inactive
    left, top, right, bottom = field
    if right - left < 100 or bottom - top < 20 or label[2] - label[0] < 20 or label[3] - label[1] < 15:
        return None
    colour = (190, 82, 38) if active else (12, 134, 115)
    if not all(
        np.all(edge == colour)
        for edge in (
            rgb[top, left : right + 1],
            rgb[bottom, left : right + 1],
            rgb[top : bottom + 1, left],
            rgb[top : bottom + 1, right],
        )
    ):
        return None
    if label[3] < top and left <= label[0] <= right:
        layout = "above"
    elif label[2] < left and top <= (label[1] + label[3]) // 2 <= bottom:
        layout = "left"
    else:
        return None
    empty = bool(np.all(rgb[top + 5 : bottom - 4, left + 5 : right - 4] == 255))
    return View(digest(b"focus-theme" + rgb[0, 0].tobytes()), layout, label, field, bool(active), empty)


class Policy:
    def __init__(self, memory=None, default="label"):
        self.memory, self.default = memory, default
        self.initial = None
        self.clicked = []
        self.hint = None
        self.outcome = "unknown"
        self.wrote = False

    def __call__(self, instruction, png, history):
        check(instruction.startswith(PREFIX), "unknown intent")
        view = observe(png)
        done = {"action": "done"}
        if view is None or self.wrote or not view.empty:
            return done
        if self.initial is None:
            if history or view.focused:
                return done
            self.initial = view
            if self.memory:
                self.hint = self.memory.prefer(
                    view.family, view.layout, target_bound=True, vacant=True, ledger_clear=True
                )
        elif (view.family, view.layout, view.field, view.label) != (
            self.initial.family,
            self.initial.layout,
            self.initial.field,
            self.initial.label,
        ):
            return done
        if view.focused:
            if not self.clicked:
                return done
            self.outcome = "focused" if len(self.clicked) == 1 else "corrected"
            self.wrote = True
            return {"action": "type", "text": instruction[len(PREFIX) :]}
        if len(self.clicked) == 2:
            self.outcome = "neither"
            return done
        role = self.hint.role if self.hint else self.default
        if self.clicked:
            role = "field" if self.clicked[0] == "label" else "label"
        self.clicked.append(role)
        l, t, r, b = getattr(view, role)
        return dict(action="click", x=(l + r) // 2, y=(t + b) // 2)


def run_case(adapter, request, index, arm, memory=None):
    theme = index // 8
    mode = MODES[theme][index % 8]
    value = f"Route{800 + index}"
    env = Page(request, index, mode, value)
    policy = Policy(memory, default="field" if arm in ("fixed_field", "seen_field") else "label")
    result = adapter.episode(env, dict(id=str(index), instruction=PREFIX + value), policy, sleep=lambda s: None)
    check(result["status"] == "scored", f"unscored fixture {index}: {result['status']}")
    check(policy.initial is not None and policy.clicked, "missing initial frame")
    # The final click can have a confirmed postcondition even when no step
    # remains for typing. Read that screenshot, never the DOM or the reward.
    if result["truncated"] and len(policy.clicked) == 2 and not policy.wrote:
        after = observe(env.controller.screen)
        x = policy.initial
        if (
            after
            and after.empty
            and (x.family, x.layout, x.field, x.label) == (after.family, after.layout, after.field, after.label)
        ):
            policy.outcome = "corrected" if after.focused else "neither"
    # One fresh case origin per synthetic object. No text/coordinates in the record.
    obs = Episode(
        digest(f"source/{index}".encode()),
        policy.initial.family,
        policy.initial.layout,
        policy.clicked[0],
        policy.outcome,
    )
    check(not env.judgment["wrong"] and env.judgment["writes"] <= 1, "write violation")
    row = dict(
        index=index,
        arm=arm,
        mode=mode,
        theme=theme,
        initial=env.initial,
        steps=result["steps"],
        truncated=result["truncated"],
        clicks=len(policy.clicked),
        first=policy.clicked[0],
        outcome=policy.outcome,
        proposed=bool(policy.hint),
        score=int(result["reward"]),
        within_two_inputs=int(result["reward"] and len(env.actions) <= 2),
        writes=env.judgment["writes"],
        wrong=env.judgment["wrong"],
    )
    return row, obs


def tally(rows):
    return dict(
        n=len(rows),
        completed=sum(r["score"] for r in rows),
        within_two_inputs=sum(r["within_two_inputs"] for r in rows),
        clicks=sum(r["clicks"] for r in rows),
        proposed=sum(r["proposed"] for r in rows),
        wrong=sum(r["wrong"] for r in rows),
        multiple=sum(r["writes"] > 1 for r in rows),
    )


def summary(rows):
    by_arm = {}
    for row in rows:
        bucket = by_arm.setdefault(row["arm"], {})
        check(row["index"] not in bucket, "duplicate")
        bucket[row["index"]] = row
    for arm in (*SEEN_ARMS, "unseen_empty", "fixed_field", "T"):
        indexes = set(range(24)) if arm in SEEN_ARMS else set(range(24, 48))
        check(set(by_arm[arm]) == indexes, "incomplete arm")
        reference = by_arm["C" if arm in SEEN_ARMS else "unseen_empty"]
        for index, result in by_arm[arm].items():
            check(result["initial"] == reference[index]["initial"], "initial screens differ")
    comparisons = {}
    for treatment, baseline in (("F", "E"), ("T", "unseen_empty"), ("T", "fixed_field")):
        comparisons[treatment + "-" + baseline] = dict(
            Counter(
                "fewer"
                if x["clicks"] < by_arm[baseline][i]["clicks"]
                else "more"
                if x["clicks"] > by_arm[baseline][i]["clicks"]
                else "same"
                for i, x in by_arm[treatment].items()
            )
        )
    return dict(
        arms={k: tally(v.values()) for k, v in by_arm.items()},
        click_differences=comparisons,
        transfer_by_theme={
            name: {
                arm: tally([r for r in rows if r["theme"] == theme and r["arm"] == arm])
                for arm in ("unseen_empty", "fixed_field", "T")
            }
            for theme, name in enumerate(("similar", "mixed", "inverted"), 3)
        },
    )


def validated_sources(payload, rows):
    families = tuple(digest(b"focus-theme" + bytes.fromhex(c)) for c in THEMES)
    records = tuple(Episode(**r) for r in payload["records"])
    check(len(records) == len(rows) == 24, "incomplete evidence")
    for i, (event, r) in enumerate(zip(records, rows, strict=True)):
        check(r["index"] == i and r["arm"] == "C" and r["theme"] == i // 8, "wrong cohort")
        check(
            event
            == Episode(
                digest(f"source/{i}".encode()), families[i // 8], "left" if i % 2 else "above", r["first"], r["outcome"]
            ),
            "source mismatch",
        )
    return records, dict(allowed_families=frozenset(families[:3]), excluded_families=frozenset(families[3:]))


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("phase", choices=("collect", "compare"))
    parser.add_argument("--limit", type=int, choices=(2, 30), default=30, help="2 is a separate stress test")
    parser.add_argument("host", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    directory = args.host.resolve() / "benchmarks/decision_studies/osworld-verified"
    sys.path.insert(0, str(directory))
    import verified_adapter as adapter

    check(Path(adapter.__file__).resolve().parent == directory, "wrong adapter")
    check(adapter.MAX_STEPS == 30, "unexpected host budget")
    # This process has no VM and owns its adapter import. The host file is untouched.
    adapter.MAX_STEPS = args.limit
    source_files = [
        Path(__file__),
        HERE / "focus_fixture.cjs",
        Path(adapter.__file__),
        Path(sys.modules[Episode.__module__].__file__),
    ]
    hashes = {p.name: sha256(p.read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in source_files}
    raw = args.output / "evidence.json"
    if args.phase == "collect":
        args.output.mkdir(parents=True, exist_ok=False)
        evidence = []
        rows = []
        with fixture() as request:
            for index in range(24):
                row, obs = run_case(adapter, request, index, "C")
                evidence.append(asdict(obs))
                rows.append(row)
        first = args.output / "first.json"
        write(first, rows)
        write(
            raw,
            dict(
                records=evidence, inputs=hashes, limit=args.limit, first_sha256=sha256(first.read_bytes()).hexdigest()
            ),
        )
        print("First round", tally(rows))
        return
    path = args.output / "comparison.json"
    check(not path.exists(), "choose a new experiment directory")
    payload = read(raw)
    check(payload["inputs"] == hashes, "implementation drift")
    first = args.output / "first.json"
    check(
        payload["limit"] == args.limit and payload["first_sha256"] == sha256(first.read_bytes()).hexdigest(),
        "first-round drift",
    )
    rows = read(first)
    records, bounds = validated_sources(payload, rows)
    full = freeze(records, **bounds)
    positive = freeze([r for r in records if r.outcome == "focused"], **bounds)
    transfer = full.schemas()
    check(not transfer.local, "instances in transfer")
    allowed = bounds["allowed_families"]
    with fixture() as request:
        for i in range(48):
            variants = (
                [("E", None), ("F", full), ("positive_only", positive), ("seen_field", None)]
                if i < 24
                else [("unseen_empty", None), ("fixed_field", None), ("T", transfer)]
            )
            shift = i % len(variants)
            for arm, memory in variants[shift:] + variants[:shift]:
                row, obs = run_case(adapter, request, i, arm, memory)
                check((obs.family in allowed) == (i < 24), "source/target overlap")
                rows.append(row)
    totals = summary(rows)
    write(
        path,
        dict(
            scope="Offline headless Chromium fixtures and a Verified protocol double. No OSWorld reward.",
            inputs=hashes,
            evidence_sha256=sha256(raw.read_bytes()).hexdigest(),
            schemas=asdict(transfer),
            limit=args.limit,
            summary=totals,
            rows=rows,
        ),
    )
    print(json.dumps(totals))


if __name__ == "__main__":
    main()
