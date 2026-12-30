"""Explicit local, text-only SonicDecision-Pro choices. No downloads or fallback.

Pinned Pro d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797, CPU ONNX graphs.
Pass the pack directory containing onnx/ and a tokenizer.json.xz, or set
FREEFALL_SONIC_DIR and FREEFALL_SONIC_TOKENIZER before selecting sonic:pro.
Only the caller can authorize a proposed choice or bind it to an action.
"""

from __future__ import annotations

import asyncio
import hashlib
import json
import lzma
import os
import threading
from collections import OrderedDict
from collections.abc import Mapping, Sequence
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from time import perf_counter

from ..config import ConfigError
from .base import Answer, Frame, MalformedDecision, Question

_BACKBONE = "90c8f58aa43e9eff3d734b6231ad1c429b860fbaecf799a19c226cc2652d9c07"
_HEADS = "27c6fe4f0043b3b38b65f6904cbc5e31b66c82f7e52d28a97e9a5e32591c8156"
_TOKENIZER_XZ = "69d3f57f064ada637e7269fbd8cbe6ec6dca93f61bf4c2ed95770dddb571d355"
_TOKENIZER = "4d777ef5bdc1aa36227abdfb77c3e49e7b9c892d16e1b6bda41c393504828be4"
_TAU = 0.06325
_CACHE_BATCHES = 16
_MENU_BATCH = 16


def _checked(path: Path, digest: str) -> bytes:
    try:
        data = path.read_bytes()
    except OSError as exc:
        raise ConfigError(f"Missing or unreadable SonicDecision asset: {path.name}") from exc
    if hashlib.sha256(data).hexdigest() != digest:
        raise ConfigError(f"SonicDecision asset hash mismatch: {path.name}")
    return data


def _unit(matrix, count):
    import numpy as np

    if matrix.shape != (count, 768) or not np.isfinite(matrix).all():
        raise MalformedDecision("Invalid SonicDecision embedding")
    norms = np.linalg.norm(matrix, axis=1, keepdims=True)
    if not np.isfinite(norms).all() or np.any(norms <= 0):
        raise MalformedDecision("Invalid SonicDecision norm")
    return (matrix / norms).astype(np.float32)


def _choice_inputs(prompt, candidates, name):
    if not isinstance(candidates, Mapping) or not 2 <= len(candidates) <= 255:
        raise MalformedDecision("SonicDecision requires 2 to 255 candidates")
    keys, labels = zip(*candidates.items(), strict=True)
    if any(not isinstance(x, str) or not x.strip() for x in (name, prompt, *keys, *labels)):
        raise MalformedDecision("Expected nonempty text, candidate IDs and descriptions")
    if len({s.strip() for s in labels}) != len(labels) or len({k.strip() for k in keys}) != len(keys):
        raise MalformedDecision("Ambiguous SonicDecision IDs or descriptions")
    return keys, labels


def _menu_batches(labels):
    for i in range(0, len(labels), _MENU_BATCH):
        yield labels[i : i + _MENU_BATCH]


def _token_key(inputs):
    ids = inputs["input_ids"]
    return ids.shape, ids.tobytes(), inputs["attention_mask"].tobytes()


def _remember(cache, key, result):
    result.setflags(write=False)
    cache[key] = result
    cache.move_to_end(key)
    if len(cache) > _CACHE_BATCHES:
        cache.popitem(last=False)


@dataclass
class SonicAnswer(Answer):
    route: str = ""
    gate_similarity: float = 0.0
    needs_review: bool = True


class SonicDecider:
    name = "sonic:pro"
    text_only = True

    def __init__(self, asset_dir: str | Path, tokenizer_path: str | Path, *, threads: int = 2):
        if type(threads) is not int or threads < 1:
            raise ConfigError("SonicDecision requires a positive CPU thread count")
        folder = Path(asset_dir) / "onnx"
        raw = lzma.decompress(_checked(Path(tokenizer_path), _TOKENIZER_XZ))
        if hashlib.sha256(raw).hexdigest() != _TOKENIZER:
            raise ConfigError("SonicDecision tokenizer mismatch")
        try:
            import onnxruntime as ort
            from tokenizers import Tokenizer
        except ImportError as exc:
            raise ConfigError("sonic:pro requires onnxruntime, numpy and tokenizers") from exc
        self._tokenizer = Tokenizer.from_str(raw.decode("utf-8"))
        self._tokenizer.no_truncation()
        self._tokenizer.enable_padding(direction="right", pad_id=0, pad_token="<pad>")
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def load(name, digest):
            model = ort.InferenceSession(
                _checked(folder / name, digest), sess_options=opts, providers=["CPUExecutionProvider"]
            )
            model.disable_fallback()
            return model

        self._heads = load("heads.onnx", _HEADS)
        self._backbone = load("backbone_wasm_q4.onnx", _BACKBONE)
        self._lock = threading.Lock()
        self._labels: tuple[str, ...] = ()
        self._menu = None
        self._embeddings = None

    @contextmanager
    def embedding_session(self):
        """Bound CPU encoding reuse to one exclusive task on this pinned model.

        Only normalized embeddings for exact token batches can be reused.
        The decision head runs anew even when both of its inputs are cached.
        """
        with self._lock:
            if self._embeddings is not None:
                raise RuntimeError("SonicDecision embedding session already active")
            self._labels, self._menu = (), None
            self._embeddings = OrderedDict()
        try:
            yield
        finally:
            with self._lock:
                self._embeddings = None
                self._labels, self._menu = (), None

    def _inputs(self, strings, limit):
        import numpy as np

        tokens = self._tokenizer.encode_batch(list(strings))
        if any(len(t.ids) > limit for t in tokens):
            raise MalformedDecision(f"SonicDecision input exceeds {limit} tokens")
        return {
            "input_ids": np.asarray([t.ids for t in tokens], dtype=np.int64),
            "attention_mask": np.asarray([t.attention_mask for t in tokens], dtype=np.int64),
        }

    def _embed(self, inputs):
        (embedding,) = self._backbone.run(["embedding"], inputs)
        return _unit(embedding, len(inputs["input_ids"]))

    def _encode(self, strings, limit):
        # Called under the model lock. Keep padding and order in the key.
        inputs = self._inputs(strings, limit)
        cache = self._embeddings
        if cache is not None:
            key = _token_key(inputs)
            if key in cache:
                cache.move_to_end(key)
                return cache[key]
        result = self._embed(inputs)
        if cache is not None:
            _remember(cache, key, result)
        return result

    def prepare(
        self, prompt: str, candidates: Mapping[str, str], *, cancelled: threading.Event | None = None
    ) -> bool:
        """Best-effort embedding warmup for one background worker within embedding_session.

        True means the exact token batches were cached at publication, never an
        approval or a promise that they will still be cached at choose time.
        Cancellation is cooperative between inference calls, not inside ORT.
        A busy lock, expired session, or oversized working set skips warmup.
        """
        session = self._embeddings
        if session is None:
            return False
        _, labels = _choice_inputs(prompt, candidates, "choice")
        if len(labels) > (_CACHE_BATCHES - 1) * _MENU_BATCH:
            return False
        staged = {}
        try:
            batches = [([prompt], 383), *((batch, 95) for batch in _menu_batches(labels))]
            for strings, limit in batches:
                if cancelled is not None and cancelled.is_set():
                    return False
                if not self._lock.acquire(blocking=False):
                    return False
                try:
                    if self._embeddings is not session:
                        return False
                    inputs = self._inputs(strings, limit)
                    key = _token_key(inputs)
                    if key in staged:
                        continue
                    vector = session.get(key)
                finally:
                    self._lock.release()
                # Never hold the foreground lock for speculative CPU inference.
                # A racing choose may independently encode a cache miss.
                staged[key] = vector if vector is not None else self._embed(inputs)
            if not self._lock.acquire(blocking=False):
                return False
            try:
                if self._embeddings is not session or (cancelled is not None and cancelled.is_set()):
                    return False
                for key, vector in staged.items():
                    _remember(session, key, vector)
                return True
            finally:
                self._lock.release()
        except MalformedDecision:
            raise
        except Exception:
            raise MalformedDecision("SonicDecision inference failed") from None

    def choose(self, prompt: str, candidates: Mapping[str, str], *, name: str = "choice") -> SonicAnswer:
        """Return one caller-supplied ID. Scores are menu-relative, not proof of correctness."""
        import numpy as np

        start = perf_counter()
        keys, labels = _choice_inputs(prompt, candidates, name)
        try:
            with self._lock:
                query = self._encode([prompt], 383)
                if labels != self._labels:
                    # Bound memory even when many labels approach the token limit.
                    self._menu = np.vstack([self._encode(batch, 95) for batch in _menu_batches(labels)])
                    self._labels = labels
                menu = self._menu
                pred, route, sims = self._heads.run(["z_pred", "route", "sims"], {"zx": query, "z_menu": menu})
        except MalformedDecision:
            raise
        except Exception:
            # Tokenizer/ORT exceptions can contain caller-supplied text.
            raise MalformedDecision("SonicDecision inference failed") from None
        if (
            not all(isinstance(output, np.ndarray) for output in (pred, route, sims))
            or route.shape != ()
            or route.dtype != np.int64
            or sims.shape != (5,)
            or not np.isfinite(sims).all()
            or int(route) != (int(sims.argmax()) if sims.max() >= np.float32(0.90) else -1)
        ):
            raise MalformedDecision("Invalid SonicDecision head routing")
        logits = (_unit(pred, 1) @ menu.T)[0] / _TAU
        scores = np.exp(logits - logits.max())
        scores /= scores.sum()
        best = int(scores.argmax())
        conf = float(scores[best])
        margin = conf - float(np.partition(scores, -2)[-2])
        return SonicAnswer(
            name=name,
            kind="choice",
            choice=keys[best],
            probabilities=dict(zip(keys, scores.tolist(), strict=True)),
            latency_ms=(perf_counter() - start) * 1000,
            backend=self.name,
            confidence=conf,
            route="zeroshot" if int(route) == -1 else f"expert:{int(route)}",
            gate_similarity=float(sims.max()),
            needs_review=conf < 0.60 or margin < 0.08,
        )

    async def decide(
        self, questions: list[Question], *, text: str = "", images: Sequence[Frame] = (), state: dict | None = None
    ) -> list[Answer]:
        if images or not questions or not isinstance(text, str) or (state is not None and not isinstance(state, dict)):
            raise MalformedDecision("sonic:pro accepts text and choice questions only")
        try:
            context = json.dumps(state, ensure_ascii=False, allow_nan=False, separators=(",", ":")) if state else ""
        except (TypeError, ValueError, RecursionError) as exc:
            raise MalformedDecision("SonicDecision state must be JSON") from exc
        batch = {}
        for q in questions:
            if (
                not isinstance(q, Question)
                or q.kind != "choice"
                or q.levels is not None
                or not isinstance(q.name, str)
                or not q.name.strip()
                or q.name in batch
                or not isinstance(q.instructions, str)
                or not isinstance(q.options, list)
                or not all(isinstance(v, str) and v.strip() for v in q.options)
                or not 2 <= len(set(q.options)) == len(q.options) <= 255
            ):
                raise MalformedDecision("Invalid SonicDecision choice question")
            prompt = "\n".join(filter(None, (q.instructions, text, context)))
            batch[q.name] = (prompt, {option: option for option in q.options})
        return [
            await asyncio.to_thread(self.choose, prompt, options, name=key) for key, (prompt, options) in batch.items()
        ]


def create(model, config):
    folder = os.getenv("FREEFALL_SONIC_DIR")
    tokenizer = os.getenv("FREEFALL_SONIC_TOKENIZER")
    if model != "pro" or not folder or not tokenizer:
        raise ConfigError("Use sonic:pro with FREEFALL_SONIC_DIR and FREEFALL_SONIC_TOKENIZER")
    return SonicDecider(folder, tokenizer)
