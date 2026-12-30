"""Optional offline full-frame semantic observations. No task text or label menu.

Greedy ONNX decoding of onnx-community/Florence-2-base-ft. Never loads remote
code, fetches model data, or dispatches inputs. The caller supplies local files.
"""

from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re

import numpy as np

REVISION = "e88a44eaf3791a35eae0c5a47b3dbcd36e67eb6f"
FILES = {
    "preprocessor_config.json": "c892857e34a7082284983a7717717d39c9bf7e574f1f41d80d4c918c97502efa",
    "tokenizer.json": "d69dcdb2323e124ac4f800cb9863ddccea0d7bb11e16125e8df3bd60f2f8aeac",
    "embed_tokens_quantized.onnx": "6b2258db1c8ee9b160576ccde3cd3814d83a2edaed0dd1c6ca9ff3c38fa62214",
    "encoder_model_quantized.onnx": "f4ad7a68f1fb875d3bcf735ea14a7021b7ba7e83baf7cf10289881b4ed6d9b85",
    "decoder_model_merged_quantized.onnx": "f22f52f980c33df0efa15932c2f3db6d9d3595ce6387eca938b8cfe23dc4c641",
    "vision_encoder_quantized.onnx": "3b79d54f23f666f731549db23cb070c35a979ce19cbd9720e90e67a78dc9768c",
}


def parse_regions(text, width, height):
    """Decode consecutive groups of four location tokens. Keep labels as untrusted evidence."""
    items = []
    for match in re.finditer(r"([^<>]+)((?:<loc_\d{1,3}>){4,})", text):
        name = " ".join(match[1].split())[:160]
        coords = [int(x) for x in re.findall(r"<loc_(\d+)>", match[2])]
        if not name:
            continue
        for i in range(0, len(coords) - 3, 4):
            x, y, r, b = [
                round((v + 0.5) * size / 1000) for v, size in zip(coords[i : i + 4], (width, height, width, height))
            ]
            if x < r and y < b:
                items.append({"label": name, "box": [x, y, r, b]})
    return items


class RegionCaptioner:
    def __init__(self, folder, threads=4):
        import onnxruntime as ort
        from tokenizers import Tokenizer

        folder = Path(folder)
        for name, digest in FILES.items():
            with (folder / name).open("rb") as source:
                if hashlib.file_digest(source, "sha256").hexdigest() != digest:
                    raise ValueError("wrong model file: " + name)
        opts = ort.SessionOptions()
        opts.intra_op_num_threads = threads
        opts.inter_op_num_threads = 1
        opts.log_severity_level = 3
        opts.add_session_config_entry("session.intra_op.allow_spinning", "0")

        def session(name):
            path = folder / (name + "_quantized.onnx")
            return ort.InferenceSession(str(path), opts, providers=["CPUExecutionProvider"])

        self.tokenizer = Tokenizer.from_file(str(folder / "tokenizer.json"))
        self.cfg = json.loads((folder / "preprocessor_config.json").read_text(encoding="utf8"))
        self.vision = session("vision_encoder")
        self.embed = session("embed_tokens")
        self.encoder = session("encoder_model")
        self.decoder = session("decoder_model_merged")

    def image_features(self, bgr):
        from PIL import Image

        img = Image.fromarray(np.ascontiguousarray(bgr[:, :, ::-1]))
        size = self.cfg["size"]
        img = img.resize((size["width"], size["height"]), Image.Resampling.BICUBIC)
        x = np.asarray(img, np.float32) / 255
        x = (x - np.array(self.cfg["image_mean"], np.float32)) / np.array(self.cfg["image_std"], np.float32)
        return self.vision.run(None, {"pixel_values": np.ascontiguousarray(x.transpose(2, 0, 1)[None])})[0]

    def _embed(self, tokens):
        return self.embed.run(None, {"input_ids": np.array([tokens], dtype=np.int64)})[0]

    def decode(self, features, task, max_tokens=160):
        prompt = self.cfg["task_prompts_without_inputs"][task]
        x = np.concatenate((features, self._embed(self.tokenizer.encode(prompt).ids)), axis=1)
        mask = np.ones(x.shape[:2], np.int64)
        inputs = {"inputs_embeds": x, "attention_mask": mask}
        hidden = self.encoder.run(None, {i.name: inputs[i.name] for i in self.encoder.get_inputs()})[0]
        state = {"encoder_hidden_states": hidden, "encoder_attention_mask": mask}
        for i in self.decoder.get_inputs():
            if i.name.startswith("past_key_values."):
                state[i.name] = np.empty((1, 12, 0, 64), np.float32)
        present = [o.name.replace("present.", "past_key_values.") for o in self.decoder.get_outputs()[1:]]
        tokens = [2]
        for step in range(max_tokens):
            state["use_cache_branch"] = np.array([step > 0], np.bool_)
            state["inputs_embeds"] = self._embed(tokens[-1:])
            logits, *cache = self.decoder.run(None, state)
            for key, value in zip(present, cache, strict=True):
                if step == 0 or ".decoder." in key:
                    state[key] = value
            scores = logits[0, -1]
            if not np.isfinite(scores).all():
                raise ValueError("invalid logits")
            for i in range(len(tokens) - 2):
                if tokens[i : i + 2] == tokens[-2:]:
                    scores[tokens[i + 2]] = -np.inf
            token = 0 if not step else int(scores.argmax())
            if token == 2:
                break
            tokens.append(token)
        return self.tokenizer.decode(tokens[2:], skip_special_tokens=False)

    def observe(self, bgr, task="<DENSE_REGION_CAPTION>"):
        text = self.decode(self.image_features(bgr), task)
        return parse_regions(text, bgr.shape[1], bgr.shape[0])
