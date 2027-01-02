"""Offline counterexamples for the single-episode recorder, without a VM or model."""

from hashlib import sha256
import json
import os
from pathlib import Path
from types import SimpleNamespace
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

from benchmarks.procedural_memory import osworld_trace_probe as probe


class ProbeTests(unittest.TestCase):
    def setUp(self):
        temp = TemporaryDirectory()
        self.addCleanup(temp.cleanup)
        self.folder = Path(temp.name)
        frames = [f"{i:032x}" for i in (1, 1, 2, 2, 2)]
        self.host = dict(
            task=probe.TASK,
            upstream=probe.UPSTREAM,
            cleaned=True,
            boot_seconds=[90.0],
            schedule=probe.SCHEDULE,
            image=probe.IMAGE,
            adapter="a" * 64,
            provider="b" * 64,
            elapsed_s=190,
            before=frames[:-1],
            after=frames[1:],
            episode=dict(id=probe.TASK.split("/")[1], status="scored", steps=4, reward=0.0, truncated=False),
        )
        self.events = []
        for seq, action in enumerate(("wait", "key", "wait", "done"), 1):
            middle = ["dispatching", "confirmed"] if seq == 2 else []
            for stage in ["prepared", *middle, "observed"]:
                frame = frames[seq] if stage == "observed" else frames[seq - 1]
                self.events.append(dict(seq=seq, action=action, stage=stage, frame=frame))

    def write(self):
        data = "".join(probe.canonical(event) + "\n" for event in self.events).encode()
        (self.folder / "events.jsonl").write_bytes(data)
        self.host["journal_sha256"] = sha256(data).hexdigest()
        (self.folder / "host.json").write_bytes((probe.canonical(self.host) + "\n").encode())

    def test_complete_capture_can_have_zero_reward(self):
        self.write()
        self.assertEqual(
            probe.verify(self.folder),
            dict(steps=4, events=10, confirmed=1, observed=4, changed=1, reward=0.0, cleaned=True),
        )

    def test_static_guest_archive(self):
        folder = Path(__file__).parent / "results/osworld_trace_static"
        self.assertEqual(
            probe.checksum(folder / "host.json"), "0399cff7eb72d3c1abbdd7994d6b0c46ee55258ff666081df5de400791a69de6"
        )
        self.assertEqual(
            probe.verify(folder), dict(steps=4, events=10, confirmed=1, observed=4, changed=0, reward=0.0, cleaned=True)
        )

    def test_find_archive_does_not_mistake_constant_pixels_for_restore(self):
        folder = Path(__file__).parent / "results/osworld_trace_find"
        self.assertEqual(
            probe.checksum(folder / "host.json"), "72fe6f36d9d5e7211a2788889271fb0b7d65a9e1547ce151000839e994a18072"
        )
        self.assertEqual(
            probe.verify(folder),
            dict(
                steps=6,
                events=16,
                confirmed=2,
                observed=6,
                changed=0,
                reward=0.0,
                cleaned=True,
                open_changed=False,
                close_changed=False,
                restored=False,
            ),
        )

    def test_changed_pixels_without_an_independent_receipt_do_not_pass(self):
        folder = Path(__file__).parent / "results/osworld_trace_pad_incomplete"
        self.assertEqual(
            probe.checksum(folder / "events.jsonl"), "5181dfb21fbe636ac3244aad2152ca0e151f45c60f7ad90e8ceeafd32c006b7e"
        )
        events = [json.loads(line) for line in (folder / "events.jsonl").read_bytes().splitlines()]
        self.assertEqual(len(events), 8)
        self.assertEqual(events[2]["stage"], "confirmed")
        self.assertNotEqual(events[0]["frame"], events[-1]["frame"])
        with self.assertRaises(FileNotFoundError):
            probe.verify(folder)

    def test_fixture_gate_rejects_either_missing_receipt_or_any_score(self):
        self.events = self.events[2:]
        for item in self.events:
            item["seq"] -= 1
            if item["seq"] == 1:
                item["action"] = "click"
        self.host.update(task=None, variant="pad", before=self.host["before"][1:], after=self.host["after"][1:])
        row = self.host["episode"]
        row.update(status="fixture", id="gtk-pad", steps=3, reward=None, title=True, color=True)
        self.write()
        self.assertEqual(probe.verify(self.folder)["fixture"], "gtk-pad")
        for field, value in (("color", False), ("title", False), ("reward", 1)):
            old = row[field]
            row[field] = value
            self.write()
            with self.assertRaises(ValueError):
                probe.verify(self.folder)
            row[field] = old

    def test_incomplete_or_mismatched_evidence_even_with_recomputed_digest(self):
        for mutate in (
            lambda: self.events.pop(),
            lambda: self.events[4].update(stage="pending"),
            lambda: self.events[4].update(stage="dispatching"),
            lambda: self.events[3].update(frame="0" * 32),
            lambda: self.events[0].update(text="unexpected"),
            lambda: self.host["before"].__setitem__(1, "0" * 32),
            lambda: self.host.update(cleaned=False),
            lambda: self.host.update(boot_seconds=[None]),
            lambda: self.host.update(variant="find"),
            lambda: self.host.update(variant="unrecognized"),
            lambda: self.host.update(boot_seconds=[2, 3]),
            lambda: self.host.update(elapsed_s=5),
            lambda: self.host.update(adapter=None),
            lambda: self.host.pop("provider"),
            lambda: self.host.update(schedule="0" * 64),
            lambda: self.host.update(image="0" * 64),
            lambda: self.host.update(raw_text="unexpected"),
            lambda: self.host["episode"].update(steps=4.0),
            lambda: self.host["episode"].update(text="unexpected"),
            lambda: self.host["episode"].update(reward=None, status="evaluator_error"),
        ):
            with self.subTest(mutate=mutate):
                previous = json.dumps([self.events, self.host])
                mutate()
                self.write()
                with self.assertRaises(ValueError):
                    probe.verify(self.folder)
                self.events, self.host = json.loads(previous)

    def test_refuse_shared_resources(self):
        def check(job=None, connections=()):
            proc = SimpleNamespace(pid=os.getpid() + 1000, info={"name": job, "cmdline": ["other.py"]})
            fake = SimpleNamespace(
                process_iter=lambda _: [proc] if job else [],
                CONN_ESTABLISHED="ESTABLISHED",
                net_connections=lambda _: connections,
            )
            with patch.dict(sys.modules, {"psutil": fake}):
                probe.ensure_idle()

        check()
        for exe in ("qemu-system-x86_64.exe", "python.exe"):
            with self.assertRaises(SystemExit):
                check(exe)
        with self.assertRaises(SystemExit):
            check(connections=[SimpleNamespace(laddr=SimpleNamespace(port=18084), status="ESTABLISHED")])
