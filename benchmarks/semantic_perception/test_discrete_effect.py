"""Synthetic controls and receipts only. No host or inference."""

from copy import deepcopy
import json
import unittest
from unittest.mock import patch

from freefall.perception.discrete_effect import DiscreteEffect

if __package__:
    from . import analogy
else:
    import analogy


class Panel:
    def __init__(self):
        self.n = self.t = 0
        self.overlap = False
        self.values = [20, 22, 21, 23]
        self.events = []
        self.agent = analogy.Analogies({"click": "compare"}, lambda **row: self.events.append(row))

    def frame(
        self,
        *,
        stable=2,
        epoch=1,
        stream="live",
        reset=None,
        stale=False,
        move=False,
        pulse=False,
        gap=1,
        jitter=False,
        layout=False,
    ):
        self.n += gap
        ms = 90 * self.n
        self.t = ms + 15
        state = dict(stream=stream, epoch=epoch, seq=self.n, ms=ms, expires_ms=ms + 100, phase="quiet", reset=reset)
        rows, refs, controls = [], [], []
        for i, value in enumerate(self.values):
            x = 45 + (10 if self.overlap and i == 1 else 64 * i)
            center = x + int(move and not i)
            radius = 19 if pulse and not i else 15 + int(jitter and not i)
            box = [center - radius, 90 - radius, center + radius, 90 + radius]
            goal = (150, 100, 200)
            current = (value, 100, 200)
            refs.append(dict(box=[x - 11, 10, x + 11, 32], bgr=goal))
            controls.append(dict(box=box, bgr=current))
            rows.append(
                dict(
                    index=i,
                    candidate_index=i,
                    box=box,
                    point=[center, 90],
                    confidence=1 - i * 0.03,
                    reference_bgr=goal,
                    bgr=current,
                    status="match" if value == 150 else "mismatch",
                    stable_frames=stable,
                )
            )
        report = dict(
            ms=ms - int(stale),
            reference=dict(members=refs),
            candidate=dict(members=controls),
            status="observed",
            reset="layout" if pulse or layout else None,
            stable_frames=stable,
            comparisons=rows,
        )
        original = deepcopy((state, report))
        result = self.agent.observe(None, state, None, report)
        assert (state, report) == original
        return result

    def start(self):
        assert self.frame() is None
        return self.frame()

    def finish(self):
        self.agent.flush()
        self.agent.flush()
        (event,) = [e for e in self.events if e["event"] == "cycle_effect"]
        return event

    def change(self, offer, value):
        self.t += 5
        self.agent.receipt(offer)
        self.values[(offer["points"][0][0] - 45) // 64] = value
        self.frame(stable=1)
        return self.frame()


class TestEffects(unittest.TestCase):
    def setUp(self):
        self.p = Panel()
        cm = patch.object(analogy, "perf_counter", lambda: self.p.t / 1000, create=True)
        cm.start()
        self.addCleanup(cm.stop)

    def test_one_then_repeated_support_are_scored_only_after_receipt_and_two_reads(self):
        p = self.p
        offer = p.start()
        frozen = deepcopy(offer)
        second = p.change(offer, 150)
        assert offer == frozen
        third = p.change(second, 150)
        p.change(third, 150)
        r = p.finish()
        assert r["counts"]["sent"] == r["counts"]["verified"] == 3
        assert r["single"]["n"] == r["supported"]["n"] == 1
        assert r["single"]["mean_error"] == 0 and r["single"]["mean_hold"] == 128
        assert r["supported"]["mean_hold"] == 129
        assert r["mean_age_ms"] == 15 and r["mean_receipt_gap_ms"] == 5
        assert all(k not in json.dumps(r, allow_nan=False) for k in ("signature", "box", "bgr", "points", "target_id"))
        assert len([e for e in p.events if e["event"] == "cycle_feedback"]) == 3

    def test_no_receipt_no_learning_and_reconstructed_item_is_not_the_issued_offer(self):
        p = self.p
        issued = p.start()
        p.frame()
        p.change(issued, 150)
        p.change(deepcopy(p.frame()), 150)
        assert p.finish()["counts"].get("verified", 0) == 0

    def test_changed_but_still_different_is_a_real_sample(self):
        p = self.p
        offer = p.change(p.start(), 90)
        assert offer["signature"] and offer["tone"] == (90, 100, 200)
        assert p.finish()["counts"]["verified"] == 1
        assert any(e.get("outcome") == "still_differs" for e in p.events)

    def test_failed_prediction_is_scored_and_isolates_only_memory(self):
        p = self.p
        offer = p.change(p.start(), 150)
        third = p.change(offer, 90)
        assert third and third["op"] == "click"
        p.change(third, 150)
        result = p.finish()
        assert result["single"]["mean_error"] == 60 and result["single"]["within"] == 0
        assert result["counts"]["conflicts"] == 1 and result["counts"]["learned"] == 1
        assert len([e for e in p.events if e["event"] == "cycle_feedback"]) == 3

    def test_interruption_movement_scope_expiry_and_other_inputs_are_not_feedback(self):
        for defect in (
            "interrupt",
            "gap",
            "epoch",
            "source",
            "invalid",
            "generation",
            "moved",
            "peer",
            "stale",
            "expired",
            "double",
            "other",
            "missing",
            "unchanged",
            "clock",
        ):
            with self.subTest(defect=defect):
                self.p = p = Panel()
                offer = p.start()
                if defect == "expired":
                    p.t += 150
                if defect == "clock":
                    p.t -= 5
                if defect == "other":
                    offer["tone"] = (21, 100, 200)
                p.agent.receipt(offer)
                if defect == "double":
                    p.agent.receipt(offer)
                if defect == "generation":
                    p.agent.generation += 1
                if defect == "interrupt":
                    p.agent.interrupt()
                if defect != "unchanged":
                    p.values[0] = 150
                if defect == "peer":
                    p.values[2] = 85
                p.frame(
                    **dict(
                        gap=dict(gap=2),
                        epoch=dict(epoch=2),
                        source=dict(stream="new"),
                        moved=dict(move=True),
                        invalid=dict(reset="lost"),
                        stale=dict(stale=True),
                    ).get(defect, {})
                )
                if defect != "missing":
                    p.frame()
                r = p.finish()
                assert r["counts"].get("verified", 0) == 0
                assert r["single"]["n"] == r["supported"]["n"] == 0

    def test_only_centered_temporary_enlargement_and_exact_return_permit_readback(self):
        p = self.p
        p.agent.receipt(p.start())
        p.values[0] = 150
        p.frame(pulse=True, stable=1)
        p.frame(stable=1)
        p.frame()
        assert p.finish()["counts"]["verified"] == 1

    def test_two_settled_readbacks_need_exact_shape_both_times(self):
        p = self.p
        p.agent.receipt(p.start())
        p.values[0] = 150
        p.frame(jitter=True, stable=1)
        p.frame()
        assert any(e.get("reason") == "isolated_change" for e in p.events)
        assert not p.finish()["counts"].get("verified")

    def test_layout_reset_between_offers_retires_support(self):
        p = self.p
        p.change(p.start(), 150)
        p.frame(layout=True)
        p.change(p.frame(), 150)
        assert p.finish()["single"]["n"] == 0

    def test_break_between_actions_loses_old_support(self):
        p = self.p
        p.change(p.start(), 150)
        p.frame(gap=2)
        p.frame()
        p.change(p.frame(), 150)
        assert p.finish()["single"]["n"] == 0

    def test_side_fault_does_not_change_original_offers_receipts_or_log(self):
        p = self.p
        offer = p.start()
        with patch.object(p.agent.feedback.effect, "accept", side_effect=RuntimeError("side fault")):
            next_offer = p.change(offer, 150)
        assert next_offer and next_offer["op"] == "click"
        assert offer["signature"] in p.agent.tones
        assert any(e.get("outcome") == "now_matches" for e in p.events)
        assert p.finish()["disabled"]

    def test_overlapping_peer_never_supplies_a_training_case(self):
        p = self.p
        p.overlap = True
        p.change(p.start(), 150)
        assert not p.finish()["counts"].get("learned")

    def test_constructor_fault_only_disables_the_observer(self):
        with patch.object(analogy, "_CycleEffect", side_effect=RuntimeError("not available")):
            self.p = p = Panel()
        assert p.start()["op"] == "click"
        assert p.finish()["disabled"]

    def test_foreground_offers_and_feedback_are_identical_with_observer_disabled(self):
        traces = []
        for enabled in (True, False):
            self.p = p = Panel()
            if not enabled:
                p.agent.feedback.effect = None
            proposals = [p.start()]
            for value in (150, 90, 150, 150):
                proposals.append(p.change(proposals[-1], value))
            traces.append((proposals, p.events, p.agent.tones))
        assert traces[0] == traces[1]


class TestDiscreteResponse(unittest.TestCase):
    def setUp(self):
        self.m = DiscreteEffect(radius=3)
        self.n = 0

    def tick(self, scope="session"):
        self.n += 1
        t = 50 * self.n
        return self.m.begin(scope, self.n, t, t + 50, t + 5)

    def example(self, before, after):
        assert self.tick()
        key = (self.n, 2)
        value = self.m.freeze(key[1], before, lambda: self.n * 50 + 10)
        assert self.m.accept(key, self.n * 50 + 20)
        assert self.tick() and self.tick()
        assert self.m.verify(key, after, self.n * 50 + 10)
        return value

    def test_a_singleton_is_scored_but_never_returned(self):
        first = [51]
        observed = [110]
        assert self.example(first, observed) is None
        first[0] = 26
        observed[0] = 91
        assert self.example([52], [112]) is None
        assert self.example([50], [111]) == (112,)
        r = self.m.summary()
        assert r["single"]["n"] == r["supported"]["n"] == 1
        assert r["single"]["mean_error"] == 2 and r["single"]["mean_hold"] == 60
        assert r["counts"]["cold_sent"] == 1

    def test_ambiguous_query_isolated_until_a_new_scope(self):
        self.example((11,), (101,))
        self.example((17,), (202,))
        assert self.tick()
        assert self.m.freeze(2, (14,), lambda: self.n * 50 + 10) is None
        assert not self.m.preview and not self.tick()
        assert self.tick("other")
        assert self.m.freeze(2, (11,), lambda: self.n * 50 + 10) is None

    def test_expired_and_nonfinite_values_are_unknown(self):
        assert self.tick()
        assert self.m.freeze(2, (float("nan"),), lambda: self.n * 50 + 10) is None
        assert not self.m.preview
        assert self.tick()
        assert self.m.freeze(2, (14,), lambda: self.n * 50 + 60) is None
        assert not self.m.preview
        assert self.tick()
        self.m.freeze(2, (14,), lambda: self.n * 50 + 10)
        key = self.n, 2
        assert self.m.accept(key, self.n * 50 + 20)
        assert self.tick() and self.tick()
        assert not self.m.verify(key, (float("inf"),), self.n * 50 + 10)
        assert not self.m.history
