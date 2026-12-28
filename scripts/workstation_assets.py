"""Install or verify the pinned, redistributable-by-source Windows runtime assets.

Only fetch on --install. --cache reads release filenames offline. This never
opens the user's profile, imports credentials or starts a downloaded program.
"""

import argparse
import hashlib
import json
from pathlib import Path
import shutil
import tarfile
from tempfile import TemporaryDirectory
from urllib.request import urlopen
from zipfile import ZipFile

ROOT = Path(__file__).resolve().parents[1]
MANIFEST = ROOT / "packaging/windows-assets.json"


def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()


def ready(folder, spec):
    return all(
        (folder / name).is_file() and digest(folder / name) == expected for name, expected in spec["files"].items()
    )


def copy(stream, path):
    with stream, path.open("xb") as out:
        shutil.copyfileobj(stream, out, 1024 * 1024)


def install(folder, spec, cache=None):
    files = spec["files"]
    if not files or any(Path(name).name != name or name in (".", "..") for name in files):
        raise ValueError("invalid manifest filename")
    if folder.exists():
        for name, expected in files.items():
            path = folder / name
            if path.exists() and (not path.is_file() or digest(path) != expected):
                raise FileExistsError(f"现有文件与清单不同，未覆盖 {name}")
    missing = {name for name in files if not (folder / name).exists()}
    if not missing:
        return
    folder.parent.mkdir(exist_ok=True, parents=True)
    with TemporaryDirectory(dir=folder.parent) as temp:
        temp = Path(temp)
        filename = spec["url"].rsplit("/", 1)[1]
        if cache:
            archive = cache / filename
        else:
            archive = temp / "download"
            print("Downloading", filename, flush=True)
            copy(urlopen(spec["url"], timeout=120), archive)
        if digest(archive) != spec["sha256"]:
            raise ValueError(f"下载文件校验失败 {filename}")
        if spec["kind"] == "zip":
            with ZipFile(archive) as z:
                for name in missing:
                    copy(z.open(name), temp / name)
        elif spec["kind"] == "tar":
            with tarfile.open(archive, "r|bz2") as bundle:
                for member in bundle:
                    name = Path(member.name).name
                    if member.isfile() and name in missing:
                        copy(bundle.extractfile(member), temp / name)
        elif spec["kind"] == "file" and len(files) == 1:
            path = temp / next(iter(files))
            if cache:
                copy(archive.open("rb"), path)
            else:
                archive.rename(path)
        else:
            raise ValueError("invalid asset format")
        for name in missing:
            if digest(temp / name) != files[name]:
                raise ValueError(f"组件校验失败 {name}")
        folder.mkdir(exist_ok=True)
        for name in missing:
            # Windows rename is on the same volume and refuses an existing target.
            if (folder / name).exists():
                raise FileExistsError(name)
            (temp / name).rename(folder / name)


def main():
    specs = json.loads(MANIFEST.read_text(encoding="utf-8"))
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--install", action="store_true", help="安装缺失资源，默认只读校验")
    parser.add_argument("--cache", type=Path, help="本机资源目录，指定后离线安装")
    parser.add_argument("--only", choices=specs, action="append")
    args = parser.parse_args()
    if args.cache and not args.install:
        parser.error("--cache requires --install")
    ok = True
    for label in args.only or specs:
        folder = ROOT / ".tools" / label
        spec = specs[label]
        try:
            if args.install:
                install(folder, spec, args.cache)
            if ready(folder, spec):
                print(label, "OK")
                continue
            print(label, "缺失或校验不一致")
        except Exception as exc:
            print(
                label,
                type(exc).__name__,
                str(exc) if isinstance(exc, (ValueError, FileExistsError)) else "请核对资源文件或网络",
            )
        ok = False
    return 0 if ok else 1


if __name__ == "__main__":
    raise SystemExit(main())
