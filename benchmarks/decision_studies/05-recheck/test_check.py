"""Synthetic interleavings. No model weights required."""

import unittest
from dataclasses import replace
from types import SimpleNamespace

from test_memory import event, fixture, form, interrupt, voice

from recheck import Review, decide

YES = SimpleNamespace(choice="apply", needs_review=False, confidence=0.9)


def candidate(*, contract=True):
    engine = fixture()
    interrupt(engine)
    engine.push([form(90)])
    req = engine.push([form(100)])
    return Review(engine, req, immutable=contract)


class ReviewTests(unittest.TestCase):
    def test_third_matching_read_does_not_erase_old_window(self):
        for cap in (90, 95, 100, 104, 110):
            with self.subTest(cap=cap):
                r = candidate()
                r.answer(r.request, YES, 105)
                r.push([form(111, "0", cap=110)])
                r.push([form(113, "1", cap=cap)])
                self.assertFalse(r.finish(120))
        r = candidate()
        r.answer(r.request, YES, 105)
        r.push([form(111, "0", cap=110)])
        self.assertTrue(r.finish(120))

    def test_out_of_order_conflict_at_either_side_of_offer(self):
        from probe import run
        from scenes import build

        for kind in ("view", "ocr"):
            for when in (431, 457, 461, 462):
                with self.subTest(kind=kind, when=when):
                    c = build("editor", "returned")
                    if kind == "ocr":
                        packet = event(when, "ocr", ("r2", (("x", "z"),)), cap=48, scope=c.scope)
                    else:
                        data = dict(c.batches[-1][0]["data"], edition="changed")
                        packet = event(when, "view", data, cap=370, scope=c.scope)
                    batches = sorted(c.batches + [[packet]], key=lambda b: b[0]["arrival"])
                    forced = dict(
                        reply_ns=15000000,
                        before_ns=15000000,
                        total_ns=15000000,
                        response=dict(choice="apply", needs_review=False, confidence=1, latency_ms=15),
                    )
                    row = run(batches, "split", None, False, replay=forced)
                    self.assertEqual(row["status"] == "passed", when > 461)

    def test_original_counterexample(self):
        m = fixture()
        interrupt(m)
        m.push([form(90)])
        req = m.push([form(100)])
        m.push([event(105, "ocr", ("v2", (("a", "z"),)))])
        m.push([event(110, "reply", req.serial)])
        self.assertEqual(m.approved.target, ("k", "2"))  # frozen candidate study only

    def test_new_binding_before_or_after_model(self):
        for before in (True, False):
            for version in ("v", "v2", None):
                with self.subTest(before=before, version=version):
                    r = candidate()
                    if not before:
                        r.answer(r.request, YES, 104)
                    r.push([event(105, "ocr", (version, (("a", "z"),)))])
                    if before:
                        r.answer(r.request, YES, 106)
                    self.assertFalse(r.finish(120))

    def test_invisible_swap_pair(self):
        # Identical observations with two possible mappings are insufficient.
        for hidden in ("k", "z"):
            with self.subTest(hidden=hidden):
                r = candidate(contract=False)
                self.assertFalse(r.ready(103))
                r.answer(r.request, YES, 104)
                self.assertFalse(r.finish(120))

    def test_visible_current_mapping_does_not_require_prior_card(self):
        m = fixture("clear")
        interrupt(m)
        m.push([event(81, "ocr", ("v", (("a", "k"),)))])
        m.push([form(90)])
        r = Review(m, m.push([form(100)]), immutable=False)
        self.assertTrue(r.ready(102))
        r.answer(r.request, YES, 105)
        self.assertTrue(r.finish(118))
        self.assertFalse(r.finish(119))

    def test_answer_original_only(self):
        for bad in (
            SimpleNamespace(choice="wait", needs_review=False),
            SimpleNamespace(choice="apply", needs_review=True),
            None,
        ):
            r = candidate()
            r.answer(r.request, bad, 105)
            self.assertFalse(r.finish(119))
        r = candidate()
        r.answer(replace(r.request, serial=1), YES, 105)
        self.assertFalse(r.finish(119))
        r = candidate()
        r.push([event(104, "reply", r.request.serial)])
        self.assertFalse(r.finish(119))

    def test_revoke_through_last_instant(self):
        for batch in (
            [voice(117, "onset", 3, 1)],
            [event(117, "reply", 2), voice(117, "onset", 3, 1), voice(117, "final", 3, 2, "")],
            [event(117, "sent", (1, ("k", "1")))],
            [event(117, "gap")],
            [event(117, "open", 500, scope="s/1")],
            [form(117, "1")],
            [form(117, "1", cap=100)],
        ):
            with self.subTest(batch=batch):
                r = candidate()
                r.answer(r.request, YES, 105)
                r.push(batch)
                self.assertFalse(r.finish(117))

    def test_old_reply_does_not_kill_new(self):
        r = candidate()
        r.push([event(103, "reply", 1)])
        r.answer(r.request, YES, 105)
        self.assertTrue(r.finish(117))

    def test_late_and_rewind(self):
        for reply, sent, expected in (
            (278, 290, True),
            (278, 291, False),
            (279, 291, False),
            (140, 139, False),
            (105, 116, False),
            (101, 120, False),
        ):
            r = candidate()
            r.answer(r.request, YES, reply)
            self.assertEqual(r.finish(sent), expected)

    def test_wait_is_present_in_both_menus(self):
        calls = []

        def choose(prompt, menu):
            calls.append((prompt, menu))
            return YES

        for static in (False, True):
            r = candidate()
            self.assertIs(decide(SimpleNamespace(choose=choose), r.request, static), YES)
        self.assertEqual(calls[0][0], calls[1][0])
        self.assertNotEqual(calls[0][1], calls[1][1])
        self.assertTrue(all(set(menu) == {"apply", "wait"} for _, menu in calls))
