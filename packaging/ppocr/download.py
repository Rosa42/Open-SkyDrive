"""Fetch official PP-OCRv5 mobile ONNX models pinned to their Hub revisions."""

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.request import urlopen

ROOT = Path(__file__).resolve().parent / "models"
SPECS = {
    "det": (
        "e6f4fa85f00e168c862bc462aebca69eef9b3d3d",
        4826518,
        "a431985659dc921974177a95adcfbb90fd9e51989a5e04d70d0b75f597b6e61d",
        903,
        "579d10695d2dd6e85c5ecba02d151ae5c077aa49",
    ),
    "rec": (
        "ed152b8b495f84de93cda5709d768548a9127622",
        16534782,
        "da72dc72ca4dc220df0dfde68c1dedc31c58d3e76a25871122e5056227d50092",
        148345,
        "176f6d552a120e6fa0a812089fb36c1bb983ce28",
    ),
}


def get(pair):
    kind, ext = pair
    rev, n, sha, m, blob = SPECS[kind]
    name = f"inference.{ext}"
    path = ROOT / kind / name
    path.parent.mkdir(parents=True, exist_ok=True)
    url = f"https://huggingface.co/PaddlePaddle/PP-OCRv5_mobile_{kind}_onnx/resolve/{rev}/{name}"

    def valid(data):
        if ext == "onnx":
            return len(data) == n and hashlib.sha256(data).hexdigest() == sha
        return (
            len(data) == m
            and hashlib.sha1(f"blob {m}\0".encode() + data).hexdigest() == blob
        )

    if path.exists() and valid(path.read_bytes()):
        print("Verified local", kind, name)
        return
    for i in range(4):
        try:
            with urlopen(url, timeout=40) as resp:
                data = resp.read(max(n, m) + 1)
            if not valid(data):
                raise ValueError("Content mismatch")
            temp = path.with_suffix("." + ext + ".part")
            temp.write_bytes(data)
            temp.replace(path)
            print("Verified", kind, name, len(data), flush=True)
            return
        except (OSError, ValueError) as exc:
            print(
                "Retry",
                kind,
                name,
                type(exc).__name__,
                getattr(exc, "code", None),
                flush=True,
            )
            time.sleep(1 + i)
    raise RuntimeError("Download failed for " + str(pair))


if __name__ == "__main__":
    with ThreadPoolExecutor(4) as pool:
        list(pool.map(get, [(k, e) for k in SPECS for e in ("onnx", "yml")]))
