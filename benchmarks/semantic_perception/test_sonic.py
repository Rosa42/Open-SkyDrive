"""Offline adapter checks. Uses in-memory graph doubles, no model files or network."""

import asyncio
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
from concurrent.futures import ThreadPoolExecutor
from unittest.mock import patch

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parents[2] / "src"))
from freefall.config import ConfigError  # noqa: E402
from freefall.decide import sonic  # noqa: E402
from freefall.decide.base import MalformedDecision, Question  # noqa: E402


class FakeTokenizer:
    def encode_batch(self, texts):
        width = max(map(len, texts))
        return [SimpleNamespace(ids=[1 if t.startswith("x") else 0] * width, attention_mask=[1] * width) for t in texts]


class Backbone:
    def __init__(self):
        self.calls = 0

    def run(self, names, inputs):
        self.calls += 1
        tokens = inputs["input_ids"]
        result = np.zeros((len(tokens), 768), np.float32)
        result[np.arange(len(tokens)), tokens[:, 0]] = 1
        return [result]


class Head:
    def __init__(self):
        self.route = -1
        self.sims = np.zeros(5, np.float32)

    def run(self, names, inputs):
        return inputs["zx"], np.array(self.route, np.int64), self.sims


def offline():
    model = object.__new__(sonic.SonicDecider)
    model._lock = threading.Lock()
    model._tokenizer = FakeTokenizer()
    model._backbone = Backbone()
    model._heads = Head()
    model._labels = ()
    model._menu = None
    model._embeddings = None
    return model


class TestSonic(unittest.TestCase):
    def setUp(self):
        self.model = offline()

    def test_requires_pinned_assets_and_explicit_backend(self):
        with patch.dict(os.environ, {"FREEFALL_SONIC_DIR": "", "FREEFALL_SONIC_TOKENIZER": ""}):
            with self.assertRaises(ConfigError):
                sonic.create("pro", None)
        with self.assertRaises(ConfigError):
            sonic.create("nano", None)
        with self.assertRaisesRegex(ConfigError, "Missing"):
            sonic.SonicDecider(".", Path(__file__) / "absent")
        with self.assertRaisesRegex(ConfigError, "hash mismatch"):
            sonic.SonicDecider(".", __file__)

    def test_key_binding_and_last_menu_cache(self):
        result = self.model.choose("x", {"one": "stay", "two": "xray"})
        self.assertEqual(result.choice, "two")
        self.assertEqual(result.route, "zeroshot")
        self.assertFalse(result.needs_review)
        self.assertAlmostEqual(sum(result.probabilities.values()), 1, places=6)
        self.assertEqual(self.model._backbone.calls, 2)
        other = self.model.choose("x", {"left": "stay", "right": "xray"})
        self.assertEqual(other.choice, "right")
        self.assertEqual(self.model._backbone.calls, 3)
        self.assertEqual(self.model.choose("x", {"left": "xray", "right": "stay"}).choice, "left")
        self.assertEqual(self.model._backbone.calls, 5)

    def test_real_head_route_contract_and_ambiguity(self):
        self.model._heads.route = 2
        self.model._heads.sims[2] = 0.95
        answer = self.model.choose("find", {"a": "first", "b": "second"})
        self.assertTrue(answer.needs_review)
        self.assertEqual(answer.route, "expert:2")
        self.model._heads.route = 3
        with self.assertRaises(MalformedDecision):
            self.model.choose("find", {"a": "first", "b": "second"})
        self.model._heads.sims[2] = np.nan
        with self.assertRaises(MalformedDecision):
            self.model.choose("find", {"a": "first", "b": "second"})

    def test_invalid_inputs_never_truncated_or_reassigned(self):
        for prompt, menu in [
            ("", {"a": "a", "b": "b"}),
            ("check", {"a": "same", "b": "same"}),
            ("check", {"a": "a"}),
            ("check", {"": "a", "b": "b"}),
            ("check", {"a": "a", "b": "b" * 96}),
            ("x" * 384, {"a": "a", "b": "b"}),
            ("check", {str(i): str(i) for i in range(256)}),
        ]:
            with self.subTest(length=len(prompt), size=len(menu)), self.assertRaises(MalformedDecision):
                self.model.choose(prompt, menu)

    def test_decider_contract(self):
        q = Question("action", "choice", "x", ["a", "x"])
        (answer,) = asyncio.run(self.model.decide([q], state={"version": 3}))
        self.assertEqual((answer.name, answer.choice), ("action", "x"))
        with self.assertRaises(MalformedDecision):
            asyncio.run(self.model.decide([q], images=[object()]))
        for invalid in [
            [],
            [q, q],
            [Question("risk", "score", "test")],
            [Question("confirmed", "predicate", "test")],
            [Question("action", "choice", "test", ["x", "x"])],
        ]:
            with self.assertRaises(MalformedDecision):
                asyncio.run(self.model.decide(invalid))


class TestBatchEmbeddings(unittest.TestCase):
    def test_response_recomputed_even_with_same_query_and_label_tokens(self):
        m = offline()
        with m.embedding_session(), patch.object(m._heads, "run", wraps=m._heads.run) as head:
            first = m.choose("x", {"one": "idle", "two": "xray"})
            self.assertEqual(first.choice, "two")
            m._heads.route = 3
            m._heads.sims[3] = 0.96
            second = m.choose("x", {"left": "idle", "right": "xray"})
            self.assertEqual((second.choice, second.route), ("right", "expert:3"))
            self.assertEqual(first.probabilities["two"], second.probabilities["right"])
            self.assertEqual(m._backbone.calls, 2)
            self.assertEqual(m.choose("x", {"left": "xray", "right": "idle"}).choice, "left")
            self.assertEqual(m._backbone.calls, 3)
            self.assertEqual(head.call_count, 3)
            m._heads.route = -1
            with self.assertRaises(MalformedDecision):
                m.choose("x", {"left": "idle", "right": "xray"})
        self.assertIsNone(m._embeddings)
        self.assertIsNone(m._menu)
        self.assertEqual(m._labels, ())

    def test_attention_length_limits_and_eviction(self):
        m = offline()
        with m.embedding_session():
            m._encode(["x"], 4)
            m._encode(["x"], 4)
            self.assertEqual(m._backbone.calls, 1)
            masked = SimpleNamespace(ids=[1], attention_mask=[0])
            with patch.object(m._tokenizer, "encode_batch", return_value=[masked]):
                m._encode(["x"], 4)
            self.assertEqual(m._backbone.calls, 2)
            m._encode(["x", "x"], 8)
            self.assertEqual(m._encode(["xx"], 8).shape, (1, 768))
            self.assertEqual(m._backbone.calls, 4)
            with self.assertRaises(MalformedDecision):
                m._encode(["xx"], 1)
            for length in range(3, 33):
                m._encode(["x" * length], 63)
            self.assertEqual(len(m._embeddings), 16)
            m._encode(["x"], 8)
            self.assertEqual(m._backbone.calls, 35)

    def test_nesting_and_failure_do_not_leak_vectors_into_the_next_session(self):
        m = offline()
        with self.assertRaisesRegex(ValueError, "probe"):
            with m.embedding_session():
                with self.assertRaises(RuntimeError):
                    with m.embedding_session():
                        self.fail("overlapping cache lifetimes")
                m.choose("x", {"a": "x", "b": "y"})
                raise ValueError("probe")
        self.assertIsNone(m._embeddings)
        with m.embedding_session():
            m.choose("x", {"a": "x", "b": "y"})
        self.assertEqual(m._backbone.calls, 4)


class TestPrepare(unittest.TestCase):
    menu = {"one": "idle", "two": "xray"}

    def test_requires_session_and_yields_to_busy_foreground(self):
        m = offline()
        self.assertFalse(m.prepare("x", self.menu))
        with m.embedding_session(), ThreadPoolExecutor(max_workers=1) as pool:
            with m._lock:
                self.assertFalse(pool.submit(m.prepare, "x", self.menu).result(timeout=2))
            self.assertEqual(m._backbone.calls, 0)
            self.assertFalse(m._embeddings)

    def test_only_warms_vectors_and_never_replaces_the_active_menu_or_answer(self):
        m = offline()
        with m.embedding_session(), patch.object(m._heads, "run", wraps=m._heads.run) as head:
            m.choose("live", {"a": "first", "b": "xnext"})
            old_menu, old_labels = m._menu, m._labels
            self.assertTrue(m.prepare("x", self.menu))
            self.assertTrue(m.prepare("x", self.menu))
            self.assertEqual(head.call_count, 1)
            self.assertIs(m._menu, old_menu)
            self.assertIs(m._labels, old_labels)
            self.assertTrue(all(not v.flags.writeable for v in m._embeddings.values()))
            self.assertEqual(m.choose("x", {"new": "idle", "other": "xray"}).choice, "other")
            m._heads.route = 2
            m._heads.sims[2] = 0.95
            self.assertEqual(m.choose("x", self.menu).route, "expert:2")
            self.assertEqual(head.call_count, 3)
            self.assertEqual(m._backbone.calls, 4)
            self.assertEqual(m.choose("y", self.menu).choice, "one")
            self.assertEqual(m._backbone.calls, 5)

    def test_multibatch_alignment_and_bound(self):
        m = offline()
        menu = {str(i): f"row {i}" for i in range(16)}
        menu["last"] = "xray"
        with m.embedding_session():
            self.assertTrue(m.prepare("x", menu))
            self.assertEqual(m._backbone.calls, 3)
            self.assertEqual(m.choose("x", menu).choice, "last")
            self.assertEqual(m._backbone.calls, 3)
            too_many_to_warm = {str(i): f"row {i}" for i in range(255)}
            self.assertFalse(m.prepare("x", too_many_to_warm))
            self.assertEqual(m._backbone.calls, 3)
            self.assertIn(m.choose("x", too_many_to_warm).choice, too_many_to_warm)
            self.assertLessEqual(len(m._embeddings), 16)

    def test_validation_and_failure_do_not_publish_partial_batches(self):
        m = offline()
        with m.embedding_session():
            for prompt, menu in [
                (" ", self.menu),
                ("x", {"a": "only"}),
                ("x", {"a": "same", "b": " same"}),
                ("x", {"a": "label", " a": "xray"}),
                ("x" * 384, self.menu),
                ("x", {"a": "ok", "b": "x" * 96}),
            ]:
                with self.assertRaises(MalformedDecision):
                    m.prepare(prompt, menu)
            with patch.object(m._backbone, "run", side_effect=ValueError("caller secret")):
                with self.assertRaisesRegex(MalformedDecision, "^SonicDecision inference failed$"):
                    m.prepare("x", self.menu)
            with patch.object(m._backbone, "run", return_value=[np.zeros((1, 768))]):
                with self.assertRaises(MalformedDecision):
                    m.prepare("x", self.menu)
            self.assertFalse(m._embeddings)

    def test_retired_work_skips_remaining_batches_and_publication(self):
        m = offline()
        stop = threading.Event()
        original = m._backbone.run

        def interrupt(names, inputs):
            stop.set()
            return original(names, inputs)

        with m.embedding_session(), patch.object(m._backbone, "run", side_effect=interrupt):
            self.assertFalse(m.prepare("x", self.menu, cancelled=stop))
            self.assertEqual(m._backbone.calls, 1)
            self.assertFalse(m._embeddings)
            self.assertFalse(m.prepare("x", self.menu, cancelled=stop))
            self.assertEqual(m._backbone.calls, 1)

    def test_slow_backbone_allows_foreground_and_cannot_publish_in_new_session(self):
        m = offline()
        started, release = threading.Event(), threading.Event()
        original = m._backbone.run

        def slow(names, inputs):
            if not started.is_set():
                started.set()
                release.wait(timeout=5)
            return original(names, inputs)

        with patch.object(m._backbone, "run", side_effect=slow), ThreadPoolExecutor(max_workers=2) as pool:
            try:
                with m.embedding_session():
                    request = pool.submit(m.prepare, "x", self.menu)
                    self.assertTrue(started.wait(timeout=2))
                    live = pool.submit(m.choose, "live", {"a": "first", "b": "xnext"})
                    self.assertEqual(live.result(timeout=2).choice, "a")
                with m.embedding_session():
                    release.set()
                    self.assertFalse(request.result(timeout=2))
                    self.assertFalse(m._embeddings)
                    self.assertIsNone(m._menu)
                    self.assertEqual(m._backbone.calls, 3)
            finally:
                release.set()


if __name__ == "__main__":
    unittest.main()
