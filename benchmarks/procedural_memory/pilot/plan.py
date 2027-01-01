"""Generate fixed development assignments; never append calibration rows to formal scores."""

from collections import Counter
import csv
from dataclasses import asdict, dataclass
from hashlib import sha256
from io import StringIO
import json
from pathlib import Path
import re

HERE = Path(__file__).resolve().parents[1]
PILOT_SHA = "e21564795dcde23631606f687eb930de714c32ee6ff12b6f8b50bb4ecc65e32f"
MODES = {"A": "off", "B": "guard", "C": "program", "D": "joint", "S": "shadow"}
TYPES = {"A": (), "B": ("guard",), "C": ("step",), "D": ("guard", "step"), "S": ("guard", "step")}


def require(ok, code):
    if not ok:
        raise ValueError(code)


def canonical(data):
    return json.dumps(data, sort_keys=True, separators=(",", ":"), allow_nan=False, ensure_ascii=False)


def digest(data):
    return sha256(canonical(data).encode()).hexdigest()


def opaque(s):
    return type(s) is str and bool(re.fullmatch("[0-9a-f]{32}", s))


@dataclass(frozen=True)
class Trial:
    batch: str
    suite: str
    phase: str
    ordinal: int
    domain: str
    scene: str
    arm: str
    repeat: int

    @property
    def key(self):
        return digest(asdict(self))[:32]


def pilot_cases():
    raw = (HERE / "osworld_pilot.csv").read_bytes().replace(b"\r\n", b"\n")
    require(sha256(raw).hexdigest() == PILOT_SHA, "pilot roster changed")
    rows = list(csv.DictReader(StringIO(raw.decode("utf-8"))))
    domains = Counter(r["domain"] for r in rows)
    require(len(domains) == 10 and set(domains.values()) == {3}, "pilot coverage")
    # The task ID lookup stays in the trusted runner.
    return [(r["domain"], digest([r["domain"], r["task_id"]])[:32], r["arm_order"]) for r in rows]


def schedule(batch, *, fixture=None):
    require(opaque(batch), "invalid batch")
    suite = "verified" if fixture is None else "fixture"
    cases = tuple(pilot_cases() if fixture is None else fixture)
    require(cases and len({case[1] for case in cases}) == len(cases), "nonunique scene")
    plan = []
    for phase in ("calibration", "contrast"):
        for domain, scene, order in cases:
            require(
                re.fullmatch("[a-z0-9_]{1,40}", domain) and opaque(scene) and sorted(order) == list("ABCD"),
                "bad roster",
            )
            for i, arm in enumerate("AAA" if phase == "calibration" else order, 1):
                plan.append(
                    Trial(batch, suite, phase, len(plan) + 1, domain, scene, arm, i if phase == "calibration" else 1)
                )
    return tuple(plan)


def write_plan(plan, folder):
    folder.mkdir(parents=True, exist_ok=False)
    for phase in ("calibration", "contrast"):
        with (folder / (phase + ".jsonl")).open("x", encoding="utf-8", newline="\n") as f:
            for t in plan:
                if t.phase == phase:
                    print(canonical(dict(asdict(t), trial=t.key, mode=MODES[t.arm])), file=f)


if __name__ == "__main__":
    import argparse

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("batch", help="new 32-character lowercase hex run ID")
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    write_plan(schedule(args.batch), args.output)
