"""Synthetic counterexamples, no guest or application actions."""

from copy import deepcopy
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest

from benchmarks.procedural_memory.pilot.plan import digest, schedule, write_plan
from benchmarks.procedural_memory.pilot.receipts import FIELDS, permitted, version_map
from benchmarks.procedural_memory.pilot.report import archive, build, replay, preregister


def uid(n):
    return digest(str(n))[:32]


BATCH = uid(0)
CASES = [("form", uid(i), "ABDC") for i in (1, 2, 3)]
CFG = {field: uid(field) for field in FIELDS} | dict(steps=2, timeout_ms=2000, seed=0, temperature=0, max_hint_bytes=50)
BANK = [
    dict(id=uid(i), version=uid(v), kind=k, sources=[uid("source")], bytes=40)
    for i, v, k in [(5, 7, "guard"), (6, 8, "step")]
]


def fixture():
    traces = []
    hosts = []
    for t in schedule(BATCH, fixture=CASES):
        available = permitted(version_map(BANK, ()), t.arm)
        read = [list(available)] if available else []
        last = t.scene == uid(3)
        guard = uid(7) in available and last
        offer = uid(8) if uid(8) in available and not guard else None
        accepted = offer and t.scene == uid(1)
        action = uid(t.key) if accepted else None
        d = dict(
            seq=1,
            frame=uid(1),
            binding=uid(2),
            queries=read * 2,
            blocked=[uid(7)] if guard else [],
            offer=offer,
            choice="adopted" if accepted else ("rejected" if offer else "none"),
            hint_bytes=20 if offer else 0,
            action="click" if action else "wait",
            action_id=action,
            delivery="confirmed" if action else "none",
            effect="ok" if action else "none",
            after=uid(3),
            rework=False,
        )
        end = dict(
            d,
            seq=2,
            frame=uid(3),
            queries=[],
            blocked=[],
            offer=None,
            choice="none",
            hint_bytes=0,
            action="done",
            action_id=None,
            delivery="none",
            effect="none",
            after=uid(4),
        )
        trace = dict(trial=t.key, arm=t.arm, decisions=[d, end], calls=2, tokens=12, elapsed_ms=10)
        host = dict(
            trial=t.key,
            ordinal=t.ordinal,
            reset=uid(t.ordinal),
            initial=uid(1),
            final=uid(4),
            config=digest(CFG),
            opened=digest(available),
            cache=[],
            audited=True,
            cleanup=True,
            serious=False,
            status="scored",
            reward=1 if accepted else 0,
            corrected=False,
            steps=2,
            inputs=[action] if action else [],
            readbacks=[[action, uid(3), "click", uid(2), offer, "confirmed", "ok"]] if action else [],
            failure="none" if accepted else "focus",
            trace=digest(trace),
        )
        traces.append(trace)
        hosts.append(host)
    return traces, hosts


class Protocol(unittest.TestCase):
    def setUp(self):
        self.traces, self.hosts = fixture()

    def evaluate(self, **kw):
        return build(BATCH, CFG, BANK, self.traces, self.hosts, fixture=CASES, **kw)

    def test_manifest(self):
        plan = schedule(BATCH)
        self.assertEqual([t.phase for t in plan].count("calibration"), 90)
        self.assertEqual([t.phase for t in plan].count("contrast"), 120)
        self.assertEqual(len({t.key for t in plan}), 210)
        self.assertTrue(all(t.arm == "A" for t in plan[:90]))
        with TemporaryDirectory() as root:
            out = Path(root) / "plan"
            write_plan(plan, out)
            with self.assertRaises(FileExistsError):
                write_plan(plan, out)
            self.assertEqual(len((out / "contrast.jsonl").read_bytes().splitlines()), 120)

    def test_all_denominators(self):
        products = self.evaluate()
        s = products["summary"]
        arm = s["arms"]["contrast/D"]
        self.assertEqual(
            [
                arm[k]
                for k in (
                    "queries",
                    "suggestions",
                    "adopted",
                    "rejected",
                    "guard_triggered",
                    "inputs",
                    "verified",
                    "zero",
                )
            ],
            [6, 2, 1, 1, 1, 1, 1, 2],
        )
        self.assertEqual(s["versions"]["D/" + uid(8)]["covered"], 1)
        self.assertEqual(s["versions"]["D/" + uid(7)]["calls"], 1)
        self.assertEqual(s["contrasts"]["D-B"]["rescued"], 1)
        self.assertEqual(len(products["differences"]), 12)
        self.assertEqual(len(products["versions"]), 12)
        self.assertAlmostEqual(s["contrasts"]["D-B"]["first_gain_pp"], 100 / 3)
        self.assertEqual(s["contrasts"]["D-B"]["interval95_pp"][0], 0)
        self.assertEqual(self.evaluate()["summary"], s)

    def test_missing_and_unsafe(self):
        self.hosts.pop()
        s = self.evaluate()["summary"]
        self.assertNotIn("contrasts", s)
        self.assertEqual(s["arms"]["contrast/C"]["unknown_scenes"], 1)
        self.assertEqual(s["issues"], {"missing": 1})
        self.setUp()
        self.hosts[0]["serious"] = True
        s = self.evaluate()["summary"]
        self.assertFalse(s["complete_and_safe"])
        self.assertNotIn("mean", s["arms"]["contrast/A"])

    def test_order_and_replay(self):
        self.hosts.reverse()
        self.assertTrue(self.evaluate()["summary"]["complete_and_safe"])
        self.hosts.append(self.hosts[0])
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_independent_evidence(self):
        for change in [
            dict(config=uid(1)),
            dict(ordinal=3),
            dict(initial=uid(2)),
            dict(reset=uid(2)),
            dict(cache=[uid(1)]),
            dict(opened=digest(BANK)),
            dict(reset=None),
            dict(cleanup=False),
            dict(final=None),
            dict(audited=False),
            dict(serious=0),
            dict(steps=1),
            dict(reward=True),
            dict(reward=float("nan")),
            dict(inputs=[uid(5)]),
            dict(readbacks=[[]]),
            dict(raw_text="forbidden"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.setUp()
                self.hosts[0].update(change)
                self.evaluate()

    def test_invalid_events(self):
        for change in [
            dict(queries=[[]]),
            dict(choice="adopted"),
            dict(hint_bytes=1),
            dict(action_id=uid(2)),
            dict(delivery="sent"),
            dict(seq=2),
            dict(frame=None),
            dict(rework=True),
            dict(text="hidden"),
        ]:
            with self.subTest(change=change), self.assertRaises(ValueError):
                self.setUp()
                self.traces[0]["decisions"][0].update(change)
                self.hosts[0]["trace"] = digest(self.traces[0])
                self.evaluate()

    def test_unknown_is_not_success_or_retry(self):
        t = self.traces[11]
        h = self.hosts[11]
        d = t["decisions"][0]
        d.update(effect="unknown", delivery="sent")
        h["readbacks"][0][-2:] = ["sent", "unknown"]
        h.update(trace=digest(t), status="unknown", reward=None)
        with self.assertRaises(ValueError):
            self.evaluate()
        t["decisions"].pop()
        h.update(trace=digest(t), final=d["after"], steps=1)
        s = self.evaluate()["summary"]
        self.assertEqual(s["arms"]["contrast/D"]["pending"], 1)
        self.assertNotIn("contrasts", s)
        h.update(reward=1, status="scored")
        with self.assertRaises(ValueError):
            self.evaluate()

    def test_stale_frame_or_swapped_input(self):
        for seq, change in [
            (0, dict(frame=uid(99))),
            (1, dict(frame=uid(88))),
            (0, dict(action="type")),
            (0, dict(choice="rejected")),
        ]:
            self.setUp()
            t = self.traces[11]
            t["decisions"][seq].update(change)
            self.hosts[11]["trace"] = digest(t)
            with self.assertRaises(ValueError):
                self.evaluate()
        with self.assertRaises(ValueError):
            version_map([*BANK, dict(BANK[0], version=uid(99))], ())

    def test_guard_must_not_declare_infeasible(self):
        t, h = self.traces[18], self.hosts[18]
        self.assertTrue(t["decisions"][0]["blocked"])
        t["decisions"][0]["action"] = "infeasible"
        t["decisions"].pop()
        h.update(trace=digest(t), steps=1, final=uid(3), reward=1)
        with self.assertRaisesRegex(ValueError, "guard bypass"):
            self.evaluate()

    def test_input_needs_two_guard_queries_even_if_no_offer(self):
        t, h = self.traces[10], self.hosts[10]
        self.assertEqual(t["arm"], "B")
        d = t["decisions"][0]
        d.update(action="click", action_id=uid(123), delivery="confirmed", effect="ok")
        h.update(inputs=[uid(123)], readbacks=[[uid(123), uid(3), "click", uid(2), None, "confirmed", "ok"]])
        for queries in ([], [[uid(7)]], [[uid(7)], []]):
            d["queries"] = queries
            h["trace"] = digest(t)
            with self.assertRaisesRegex(ValueError, "guard recheck"):
                self.evaluate()
        d["queries"] = [[], []]
        h["trace"] = digest(t)
        self.assertTrue(self.evaluate()["summary"]["complete_and_safe"])

    def test_offer_missing_on_recheck(self):
        self.traces[11]["decisions"][0]["queries"][-1] = []
        self.hosts[11]["trace"] = digest(self.traces[11])
        with self.assertRaisesRegex(ValueError, "missing (final|guard) recheck"):
            self.evaluate()

    def test_revoked_even_with_iterator(self):
        with self.assertRaises(ValueError):
            self.evaluate(revoked=iter([uid("source")]))

    def test_preregistration(self):
        with TemporaryDirectory() as root, self.assertRaisesRegex(ValueError, "different pre-registration"):
            archive(Path(root) / "v1", BATCH, CFG, BANK, self.traces, self.hosts, expected_plan=uid(88), fixture=CASES)

    def test_atomic_freeze_and_withdrawal(self):
        frozen = preregister(BATCH, CFG, BANK, fixture=CASES)
        with TemporaryDirectory() as root:
            out = Path(root) / "v1"
            key = archive(out, BATCH, CFG, BANK, self.traces, self.hosts, expected_plan=frozen, fixture=CASES)
            self.assertEqual(replay(out, key), self.evaluate()["summary"])
            with self.assertRaises(ValueError):
                replay(out, key, revoked=(uid("source"),))
            with self.assertRaises(ValueError):
                replay(out, uid(5))
            with self.assertRaises(ValueError):
                archive(out, BATCH, CFG, BANK, self.traces, self.hosts, expected_plan=frozen, fixture=CASES)
            altered = deepcopy(self.hosts)
            altered[11]["reward"] = 0
            other = Path(root) / "other"
            distinct = archive(other, BATCH, CFG, BANK, self.traces, altered, expected_plan=frozen, fixture=CASES)
            self.assertNotEqual(key, distinct)
            with self.assertRaises(ValueError):
                replay(other, key)
            altered[0]["cleanup"] = False
            with self.assertRaises(ValueError):
                archive(Path(root) / "v2", BATCH, CFG, BANK, self.traces, altered, expected_plan=frozen, fixture=CASES)
            self.assertFalse((Path(root) / "v2").exists())
            self.assertTrue(replay(out, key)["complete_and_safe"])
            (out / "summary.json").write_bytes(b"{}")
            with self.assertRaises(ValueError):
                replay(out, key)
