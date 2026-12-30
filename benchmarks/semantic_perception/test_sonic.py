"""Offline adapter checks. Uses in-memory graph doubles, no model files or network."""

import asyncio
import os
from pathlib import Path
import sys
import threading
from types import SimpleNamespace
import unittest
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


if __name__ == "__main__":
    unittest.main()
