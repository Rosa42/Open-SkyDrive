"""Development only. Tiny one-column practice form, no holdout generators."""
import unittest

from memory import Engine


def event(at, kind, data=None, *, cap=None, scope="s/0"):
    return dict(arrival=at, capture=at if cap is None else cap, kind=kind,
                scope=scope, data=data)


def voice(at, kind, uid, rev, text=""):
    return event(at, kind, (uid, rev, text))


def form(at, value="0", cap=None, version="v"):
    return event(at, "view", (version, 1, ("0", "1", "2"),
                              (("k", value),), False), cap=cap)


def fixture(mode="split"):
    m = Engine(mode)
    m.push([event(0, "open", 500)])
    m.push([voice(10, "onset", 1, 1)])
    m.push([voice(20, "final", 1, 2, "give a 1")])
    m.push([event(25, "ocr", ("v", (("a", "k"),)))])
    m.push([form(30)])
    r = m.push([form(40)])
    assert r and r.target == ("k", "1")
    m.push([event(50, "reply", r.serial)])
    return m


def interrupt(m, final="give a 2"):
    first = m.push([voice(60, "onset", 2, 1)])
    m.push([voice(80, "final", 2, 2, final)])
    return first


class MemoryTest(unittest.TestCase):
    def test_new_request_without_reusing_approval(self):
        m = fixture()
        self.assertIsNone(interrupt(m))
        self.assertIsNone(m.approved)
        self.assertIsNone(m.push([form(90)]))
        req = m.push([form(100)])
        self.assertIsNotNone(req)
        self.assertEqual((req.target, req.serial, req.uid), (("k", "2"), 2, 2))
        self.assertFalse(req.reused)
        self.assertIsNone(m.push([event(110, "reply", 1)]))
        self.assertIsNone(m.approved)

    def test_controls(self):
        m = fixture("clear")
        interrupt(m)
        m.push([form(90)])
        self.assertIsNone(m.push([form(100)]))
        self.assertEqual(m.push([event(110, "ocr", ("v", (("a", "k"),)))]).target,
                         ("k", "2"))
        self.assertTrue(interrupt(fixture("keep")).reused)

    def test_silence_withdrawal_and_partial(self):
        for end in ("", "wait", "cancel", "give", "give a 1 extra"):
            m = fixture()
            self.assertIsNone(m.push([voice(60, "onset", 2, 1)]))
            self.assertIsNone(m.push([voice(80, "partial", 2, 2, "wait"),
                                      voice(80, "final", 2, 3, end)]))
            self.assertIsNone(m.push([form(90)]))
            self.assertIsNone(m.push([form(100)]))

    def test_hidden_revision_and_same_batch_stop(self):
        for batch in ([voice(80, "final", 2, 3, "give a 2")],
                      [voice(80, "final", 2, 2, "give a 2"),
                       voice(80, "onset", 3, 1)]):
            m = fixture()
            m.push([voice(60, "onset", 2, 1)])
            m.push(batch)
            m.push([form(90)])
            self.assertIsNone(m.push([form(100)]))

    def test_distinct_post_final_reads(self):
        for a, b in [(form(90, cap=75), form(100)), (form(90), form(100, cap=90)),
                     (form(90), form(100, "1")), (form(90), form(100, version="v2")),
                     (form(90), event(100, "view", ("v", 1, ("1",), (), False)))]:
            m = fixture()
            interrupt(m)
            self.assertIsNone(m.push([a]))
            self.assertIsNone(m.push([b]))

    def test_barrier_survives_onset_and_requires_visible_effect(self):
        for value in ("0", "1"):
            m = fixture()
            m.push([event(55, "sent", (1, ("k", "1")))])
            interrupt(m)
            m.push([form(90, value)])
            req = m.push([form(100, value)])
            self.assertEqual(bool(req), value == "1")
            self.assertEqual(bool(m.pending), value == "0")

    def test_deadline_not_restarted(self):
        m = fixture()
        interrupt(m)
        m.push([form(460)])
        self.assertIsNone(m.push([form(490)]))
        self.assertTrue(m.late)
        self.assertEqual(m.late.until, 500)

    def test_same_version_conflict_cannot_replace_dictionary(self):
        m = fixture()
        interrupt(m)
        m.push([event(85, "ocr", ("v", (("b", "k"),)))])
        m.push([event(86, "ocr", ("v", (("a", "k"),)))])
        m.push([form(90)])
        self.assertIsNone(m.push([form(100)]))

    def test_delayed_receipt_does_not_disappear_with_approval(self):
        m = fixture()
        interrupt(m)
        m.push([event(85, "sent", (1, ("k", "1")), cap=55)])
        m.push([form(90)])
        self.assertIsNone(m.push([form(100)]))

    def test_contradiction_at_same_capture(self):
        m = fixture()
        interrupt(m)
        m.push([form(90)])
        m.push([form(95, "1", cap=90)])
        self.assertIsNone(m.push([form(100)]))

    def test_two_missing_version_labels_are_not_evidence_of_identity(self):
        m = fixture()
        interrupt(m)
        m.push([event(85, "ocr", (None, (("a", "k"),)))])
        m.push([form(90, version=None)])
        self.assertIsNone(m.push([form(100, version=None)]))

    def test_sent_barrier_even_with_full_public_reread(self):
        for mode in ("clear", "split"):
            m = fixture(mode)
            m.push([event(55, "sent", (1, ("k", "1")))])
            interrupt(m)
            m.push([event(85, "ocr", ("v", (("a", "k"),)))])
            m.push([form(90)])
            self.assertIsNone(m.push([form(100)]))

    def test_complete_but_mismatched_membership(self):
        m = fixture()
        interrupt(m)
        for t in (90, 100):
            self.assertIsNone(m.push([event(t, "view", ("v", 1, ("0", "2"), (("q", "0"),), False))]))

    def test_gap_invalidates_memory(self):
        m = fixture()
        m.push([event(55, "gap")])
        interrupt(m)
        m.push([form(90)])
        self.assertIsNone(m.push([form(100)]))

    def test_expired_visual_is_never_renewed_by_delivery(self):
        m = fixture()
        interrupt(m)
        m.push([form(90)])
        self.assertIsNone(m.push([form(300, cap=100)]))
        self.assertEqual(m.late.until, 290)

    def test_cross_scope_and_readback(self):
        m = fixture()
        m.push([event(60, "open", 500, scope="z/0")])
        for e in (voice(70, "onset", 2, 1), voice(80, "final", 2, 2, "give a 2"),
                  form(90), form(100)):
            self.assertIsNone(m.push([dict(e, scope="z/0")]))
        self.assertIsNone(m.push([event(110, "ocr", ("v", (("a", "k"),)), cap=56)]))


if __name__ == "__main__":
    unittest.main()
