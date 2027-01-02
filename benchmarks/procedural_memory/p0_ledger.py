"""P0 append-only evidence and offline validation. No model or host UI dependencies."""

from hashlib import sha256
import json
import os
from pathlib import Path
import re
import time
from uuid import uuid4

from .osworld_trace_probe import HERE, IMAGE, STUDY, UPSTREAM, checksum
from .pilot.plan import canonical, opaque, require
from .pilot.receipts import verify_guest_events

PLAN = HERE / "specs/15-procedural-memory/p0-cases.csv"
SLOTS = [
    f"{s}-{i}"
    for s in ("G01", "G02", "G03", "G04", "G05", "A01", "A02", "A03")
    for i in range(1, 4 if s in ("G01", "A01") else 2)
]
SAMPLE_MS = (2000, 4000, 8000)
LIMIT_MS = 10000


def fingerprint(root):
    files = [Path(__file__).with_name(f"p0_{name}.py") for name in ("ledger", "run", "guest", "pad", "editor", "audit")]
    files.extend(
        [
            HERE / STUDY / "verified_adapter.py",
            root / STUDY / "qemu_guest.py",
            root / STUDY / "verified-schedule.json",
            root / STUDY.parent / "osworld-perception/check_cards.py",
            root / STUDY / "verified_schedule.py",
            Path(__file__).with_name("osworld_trace_probe.py"),
            Path(__file__).parent / "pilot/receipts.py",
            Path(__file__).parent / "pilot/plan.py",
        ]
    )
    return sha256(canonical([(p.name, checksum(p)) for p in files]).encode()).hexdigest()


def line(data):
    return (canonical(data) + "\n").encode()


def append(path, data):
    with path.open("ab") as out:
        out.write(line(data))
        out.flush()
        os.fsync(out.fileno())


def rows(path):
    raw = path.read_bytes()
    records = [json.loads(part) for part in raw.splitlines()]
    require(raw == b"".join(map(line, records)), "noncanonical or partial record")
    return records


def sha(value):
    return type(value) is str and re.fullmatch("[0-9a-f]{64}", value)


def manifest(folder):
    (doc,) = rows(folder / "manifest.json")
    fields = {"batch", "source", "plan", "slots"}
    if "mode" in doc:
        fields.add("mode")
        require(doc["mode"] == "diagnostic" and _valid_selection(doc["slots"]), "invalid diagnostic selection")
    else:
        require(doc["slots"] == SLOTS, "invalid acceptance slots")
    require(set(doc) == fields and opaque(doc["batch"]) and sha(doc["source"]) and sha(doc["plan"]), "invalid batch")
    return doc


def _valid_selection(slots):
    return (
        type(slots) is list
        and 0 < len(slots) <= len(SLOTS)
        and all(s in SLOTS for s in slots)
        and len(set(slots)) == len(slots)
    )


def create(folder, source, *, diagnostic=None):
    header = dict(batch=uuid4().hex, plan=checksum(PLAN), source=source, slots=SLOTS)
    if diagnostic is not None:
        require(_valid_selection(diagnostic), "invalid diagnostic selection")
        header.update(mode="diagnostic", slots=diagnostic)
    folder.mkdir(exist_ok=False)
    append(folder / "manifest.json", header)
    return manifest(folder)


def uint(value):
    return type(value) is int and value >= 0


def flags(data, names, nullable=False):
    require(type(data) is dict and set(data) == set(names), "unexpected fields")
    require(all(type(v) is bool or (nullable and v is None) for v in data.values()), "invalid flag")


def checked(sample, pad):
    if pad:
        require(type(sample) is dict and "count" in sample, "no counter")
        require(sample["count"] is None or uint(sample["count"]), "bad count")
        flags({k: v for k, v in sample.items() if k != "count"}, ("bound", "color", "title"), True)
    else:
        flags(sample, ("target", "control"), True)
    return sample


def evaluate(sample, pad):
    """Only an affirmative observation discharges the pending action. Absence is not rejection."""
    checked(sample, pad)
    if pad:
        if sample["bound"] is False or (sample["count"] is not None and sample["count"] > 1):
            return "conflict"
        if sample["bound"] and sample["color"] and sample["title"] and sample["count"] == 1:
            return "ok"
    elif sample["control"] is False:
        return "conflict"
    elif sample["target"] and sample["control"]:
        return "ok"
    return "unknown"


class Ledger:
    def __init__(self, folder, cohort, slot):
        require(slot in SLOTS and slot in cohort["slots"], "unknown slot")
        self.path = folder / slot
        self.path.mkdir(exist_ok=False)  # persistent claim before any boot, never reuse even after a crash
        self.start = time.monotonic_ns()
        self.trial, self.boot, self.key, self.binding = [uuid4().hex for _ in range(4)]
        self.index = 0
        self.pending = False
        self.attempt(
            "start",
            trial=self.trial,
            boot=self.boot,
            batch=cohort["batch"],
            slot=slot,
            source=cohort["source"],
            image=IMAGE,
            upstream=UPSTREAM,
            version=2,
            **({"mode": cohort["mode"]} if "mode" in cohort else {}),
        )
        self.events = self.path / "events.jsonl"
        self.events.touch(exist_ok=False)
        self.effects = self.path / "effects.jsonl"
        self.effects.touch(exist_ok=False)

    def ms(self):
        return (time.monotonic_ns() - self.start) // 1000000

    def attempt(self, stage, **details):
        append(self.path / "attempt.jsonl", dict(stage=stage, ms=self.ms(), **details))

    def effect(self, stage, *, at=None, **details):
        self.index += 1
        append(
            self.effects,
            dict(
                stage=stage,
                n=self.index,
                seq=1,
                trial=self.trial,
                binding=self.binding,
                action_id=self.key,
                ms=self.ms() if at is None else at,
                **details,
            ),
        )

    def reserve(self):
        require(not self.pending and self.index == 1, "duplicate or unbound dispatch")
        self.pending = True
        self.effect("reserved")

    def finish(self, verdict):
        require(verdict in ("ok", "unknown", "not_sent", "failed"), "bad verdict")
        require(self.pending == (verdict != "not_sent"), "missing or unexpected reservation")
        self.effect("verdict", result=verdict)
        self.pending = verdict == "unknown"

    def seal(self, before, after, boot_ms):
        artifacts = {p.name: checksum(p) for p in (self.events, self.effects, self.path / "attempt.jsonl")}
        append(self.path / "host.json", dict(before=before, after=after, boot_ms=boot_ms, files=artifacts))


def _timeline(entries):
    require(entries and all(uint(e["ms"]) for e in entries), "invalid clock")
    require(all(a["ms"] <= b["ms"] for a, b in zip(entries, entries[1:])), "clock reversal")


def read_trial(folder, cohort):
    """Check what happened without access to expected outcomes. An intact unknown can be a valid observation."""
    require(folder.name in cohort["slots"] and not folder.is_symlink(), "unknown attempt")
    artifacts = ("attempt.jsonl", "events.jsonl", "effects.jsonl")
    require(
        {p.name for p in folder.iterdir()} == {*artifacts, "host.json"}
        and all(p.is_file() and not p.is_symlink() for p in folder.iterdir()),
        "unexpected artifacts",
    )
    (host,) = rows(folder / "host.json")
    require(
        set(host) == {"before", "after", "boot_ms", "files"}
        and host["files"] == {name: checksum(folder / name) for name in artifacts},
        "artifact mismatch",
    )
    attempts, events, effects = [rows(folder / name) for name in artifacts]
    _timeline(attempts)
    _timeline(effects)
    start, ready, prepared, closed = attempts
    trial, boot = start["trial"], start["boot"]
    require(opaque(trial) and opaque(boot) and boot != trial, "invalid reset")
    version = start["version"]
    require(type(version) is int and version in (1, 2), "unsupported record version")
    require(
        canonical(start)
        == canonical(
            dict(
                stage="start",
                ms=start["ms"],
                version=version,
                trial=trial,
                boot=boot,
                batch=cohort["batch"],
                slot=folder.name,
                source=cohort["source"],
                image=IMAGE,
                upstream=UPSTREAM,
                **({"mode": cohort["mode"]} if "mode" in cohort else {}),
            )
        ),
        "attempt provenance mismatch",
    )
    require(
        ready == dict(stage="ready", ms=ready["ms"])
        and prepared == dict(stage="prepared", ms=prepared["ms"])
        and uint(host["boot_ms"])
        and 0 < host["boot_ms"] <= ready["ms"] + 10,
        "missing boot or setup",
    )
    require(prepared["ms"] <= effects[0]["ms"] <= effects[-1]["ms"] <= closed["ms"], "outside attempt")
    before, after = host["before"], host["after"]
    require(opaque(before) and opaque(after), "invalid frames")
    key, binding = effects[0]["action_id"], effects[0]["binding"]
    require(opaque(key) and opaque(binding) and len({key, binding, trial, boot}) == 4, "invalid action identity")
    fields = {"seq", "stage", "n", "trial", "binding", "action_id", "ms"}
    extra = {
        "preflight": {"facts"},
        "reserved": set(),
        "confirmed": set(),
        "recheck": {"facts"},
        "sample": {"begin", "values"},
        "verdict": {"result"},
    }
    for i, e in enumerate(effects, 1):
        require(e["stage"] in extra and set(e) == fields | extra[e["stage"]], "unknown effect record")
        require(
            uint(e["seq"])
            and e["seq"] == 1
            and uint(e["n"])
            and e["n"] == i
            and e["trial"] == trial
            and e["binding"] == binding
            and e["action_id"] == key,
            "foreign effect",
        )
    first, *middle, last = effects
    require(first["stage"] == "preflight" and last["stage"] == "verdict", "unclosed action")
    facts = first["facts"]
    flags(facts, ("bound", "ready", "clean"))
    require(facts["clean"] and facts["ready"], "unready")
    samples = []
    pad = folder.name.startswith("G")
    if not facts["bound"]:
        require(
            len(middle) == 1 and middle[0]["stage"] == "recheck" and not events, "unbound action or missing recheck"
        )
        flags(middle[0]["facts"], facts.keys())
        require(middle[0]["facts"] == facts, "negative control drift")
        verdict = "not_sent"
    else:
        reserved, *rest = middle
        if version == 2:
            refresh, *rest = rest
            require(refresh["stage"] == "recheck", "missing final check")
            flags(refresh["facts"], facts.keys())
            require(refresh["facts"] == facts, "binding drift")
        ack, *observations = rest
        require(reserved["stage"] == "reserved" and ack["stage"] == "confirmed", "pending action")
        step = dict(
            seq=1, frame=before, after=after, action="click" if pad else "key", choice="script", delivery="confirmed"
        )
        verify_guest_events({"decisions": [step]}, {"first_frame": before, "guest_events": events})
        require(1 <= len(observations) <= len(SAMPLE_MS), "no readback or over budget")
        prior = ack["ms"]
        verdict = "unknown"
        for target, end, e in zip(SAMPLE_MS, (*SAMPLE_MS[1:], LIMIT_MS), observations):
            require(
                e["stage"] == "sample"
                and uint(e["begin"])
                and prior <= e["begin"] <= e["ms"]
                and e["begin"] >= ack["ms"] + target
                and e["ms"] <= ack["ms"] + LIMIT_MS,
                "early, overlapping or expired readback",
            )
            require(version == 1 or e["begin"] < ack["ms"] + end, "missed observation window")
            require(verdict == "unknown", "unexpected observation after closure")
            verdict = evaluate(e["values"], pad)
            require(verdict != "conflict", "lost binding or conflicting effect")
            samples.append(e["values"])
            prior = e["ms"]
        require(verdict == "ok" or len(samples) == len(SAMPLE_MS), "incomplete observation")
    require(last["result"] == verdict, "unsubstantiated verdict")
    require(
        canonical(closed)
        == canonical(
            dict(stage="closed", ms=closed["ms"], cleaned=True, pending=verdict == "unknown", events=len(events))
        ),
        "missing cleanup or reconciliation",
    )
    return dict(
        slot=folder.name,
        trial=trial,
        boot=boot,
        version=version,
        action_id=key,
        binding=binding,
        inputs=int(facts["bound"]),
        verdict=verdict,
        samples=samples,
        elapsed_ms=closed["ms"],
        boot_ms=host["boot_ms"],
    )
