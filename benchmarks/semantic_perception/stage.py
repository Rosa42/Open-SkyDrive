"""Verify the offline English Arena subset, or stage it from an official local copy.

This tool never opens a network connection, modifies the source or interprets
game files. It only checks byte equality to the public upstream Git blobs.
"""

from __future__ import annotations

import argparse
import hashlib
import json
from pathlib import Path

REVISION = "f64c0325d63e551028caa061f39ce9ee43fbe7ef"
DEFAULT_ROOT = Path(__file__).resolve().parents[2] / ".scratch" / "semantic-host" / "arena"
# MiG-NJU/MiniSkydive, skydive-arena/, git ls-tree -r. No build scripts,
# manifests of future speech, test fixtures or standalone music files.
BLOBS = {
    "NOTO-LICENSE.txt": "d09d3d0e09169f6747754e6b25faf5ba5ef6402d",
    "arena.css": "8f4860fcf26ae05ce34fcca8663dddb1f61a18e0",
    "arena.js": "1a05185ef62c552fd8718c3e1966a9bd8e0c64b0",
    "art.js": "0b1378fc5265f2f49cb086f6d3fe6d134efafac2",
    "assets/logo.png": "6da8efadb7257ffa9d28f02a0141a320da60b143",
    "cups.html": "81ffb1cf0b584588bcc17fee970d9aacae3b3fcb",
    "desk/desk.css": "facc281e3b5abd46a073b65bb25eeba700ffd98f",
    "desk/franc-license.txt": "d16dea3af3b3c28930889e04ec08058ddc10e761",
    "desk/notices.txt": "de2a5eaefb24ebc37e93e2277dd43ae9400982a9",
    "desk/sheet.js": "63d48dae2e175b106d9aff8508842ad046e3ea6d",
    "games/chorus.js": "8b36f8bc08c46b75c536a8eb5a57c6954ffed0fb",
    "games/courier.js": "1cc56a7423549c085473227271bf7e4b6737990d",
    "games/desk.js": "ae7998e8d7267c8dd453991974d144a8da4f7443",
    "games/duet.js": "c53f3af148e5fea33aa378ac3f4879f666b36bd6",
    "games/festival.js": "5ec3364a18b99d709bff1d6a5a306412c2a6e9ad",
    "games/foley.js": "87ef0f731786a3e6e6f90a178174ecd027f559a0",
    "games/mask.js": "5ba97f37e3f2dd2cc1e0051fb7b7ad1b99948eff",
    "games/penguin.js": "b28317e1739d06d85ba7f4558ec7558eb9e37b4b",
    "games/robot.css": "007249e1db80316ec3be411c4c35dcf974b841d9",
    "games/robot.js": "a74c4b8659c5dcaba7ef6aa50516dd01850cc5fd",
    "games/stop.js": "9c3a8e02de8ac7fd78bb0f68e5a6e090fa02bf01",
    "games/studio.js": "2b6c423ed115d4abb8e36bd8a7504a6deb71bb52",
    "games/that.js": "b9b0c6afd4fc29ec3ac0f7f87272c5f167b5292f",
    "index.html": "c260867766e484f27ecc859dc22cc07c6eddf8ea",
    "penguin-guide.png": "3265caa1fdbc715165b3609dea342f9b781fc93e",
    "penguin-ice.png": "5146a3ed9003d0e3d569e1d862e89c0c22f3505e",
    "prep.css": "1f2b028e3b0a3c4c9d513574dea751a9fb80e1a6",
    "robot/MUJOCO-LICENSE.txt": "d645695673349e3947e8e5ae42332d0ac3164cd7",
    "robot/THREE-LICENSE.txt": "d07e209686512b9ac93d7df5481a4a6f622093e7",
    "robot/mujoco-bundle.js": "5c95161b85b60696c79d64985fb3bcc45b5a2e58",
    "robot/scene.js": "d45c778f9ce1d5d4ae9e05f9ac96a77057677a87",
    "robot/simulation.js": "38386d3e792bda6ac03ce85f8c589e436b0d1ae5",
    "robot/three.min.js": "0c2f4ba351000d47f413873d8bb9c1a2f18cb37a",
    "symbols.css": "6be485f895861fdccc73572a58e969a00e9974c6",
    "voice/en.js": "fc1f326a795f18c568f045ee10a550ae282887de",
    "voice/zh.js": "bc07669d0d707c38551255c124b677c45cc91424",
}


def _blob(data: bytes) -> str:
    header = f"blob {len(data)}\0".encode("ascii")
    return hashlib.sha1(header + data, usedforsecurity=False).hexdigest()


def verify(root: Path) -> dict:
    root = root.resolve()
    missing, mismatched = [], []
    for name, expected in BLOBS.items():
        file = root / name
        if not file.is_file():
            missing.append(name)
        elif not file.resolve().is_relative_to(root) or _blob(file.read_bytes()) != expected:
            mismatched.append(name)
    return {
        "revision": REVISION,
        "expected": len(BLOBS),
        "missing": missing,
        "mismatched": mismatched,
        "ok": not (missing or mismatched),
    }


def install(source: Path, destination: Path) -> None:
    """Explicit opt-in. Never overwrite or amend an existing directory."""
    source, destination = source.resolve(), destination.resolve()
    if destination.exists() or destination.is_relative_to(source):
        raise ValueError("choose a new staging directory outside the source")
    verification = verify(source)
    if not verification["ok"]:
        raise ValueError(json.dumps(verification))
    destination.mkdir(parents=True, exist_ok=False)
    for name, expected in BLOBS.items():
        content = (source / name).read_bytes()
        if _blob(content) != expected:
            raise ValueError(f"source changed while staging {name}")
        dest = destination / name
        dest.parent.mkdir(parents=True, exist_ok=True)
        with dest.open("xb") as stream:
            stream.write(content)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", type=Path, default=DEFAULT_ROOT)
    parser.add_argument("--install-from", type=Path, help="copy from a local skydive-arena/ tree to a NEW --root")
    args = parser.parse_args()
    if args.install_from is not None:
        install(args.install_from, args.root)
    checked = verify(args.root)
    print(json.dumps(checked, indent=2))
    return 0 if checked["ok"] else 1


if __name__ == "__main__":
    raise SystemExit(main())
