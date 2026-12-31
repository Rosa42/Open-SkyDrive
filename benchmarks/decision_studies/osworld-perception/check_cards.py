"""Compare JSON definitions without reading task secrets into a report or executing setup."""

import argparse
from collections import Counter
import hashlib
import json
import os
from pathlib import Path
import subprocess

REV = "ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42"
TASK_SHA = "4b625e1ec399b86c92c6dd77d5735fbe9e70d6248b912840027029669b064daf"


def tasks(manifest):
    names = sorted(f"{d}/{i}" for d, ids in manifest.items() for i in ids)
    if (
        len(names) != 360 or len({n.split("/")[1] for n in names}) != 360
        or hashlib.sha256("\n".join(names).encode()).hexdigest() != TASK_SHA
    ):
        raise ValueError("wrong task set")
    return names


def changed(x, y):
    if x["id"] != y["id"]:
        raise ValueError("id mismatch")
    return sorted(k for k in x.keys() | y.keys() if k not in x or k not in y or x[k] != y[k])


def read(repo, paths):
    batch = "".join(f"{REV}:evaluation_examples/{p}.json\n" for p in paths).encode()
    env = dict(os.environ, GIT_TERMINAL_PROMPT="0", GIT_NO_LAZY_FETCH="1", GIT_ALLOW_PROTOCOL="")
    data = subprocess.check_output(["git", "-C", str(repo), "cat-file", "--batch"], input=batch, env=env)
    pos = 0
    for path in paths:
        stop = data.index(b"\n", pos)
        fields = data[pos:stop].split()
        if len(fields) != 3 or fields[1] != b"blob":
            raise ValueError("missing pinned task data for " + path)
        size = int(fields[2])
        pos = stop + 1
        yield data[pos:pos + size]
        pos += size + 1
    if pos != len(data):
        raise ValueError("unexpected trailing bytes")


def compare(repo, local):
    manifest = json.loads(next(read(repo, ["test_nogdrive"])))
    names = tasks(manifest)
    blobs = read(repo, ["examples/" + name for name in names])
    counts = Counter()
    keys = Counter()
    for name, data in zip(names, blobs, strict=True):
        x = json.loads(data)
        if x["id"] != name.split("/")[1]:
            raise ValueError("mismatched pinned task")
        path = local / (name + ".json")
        if not path.exists():
            counts["missing"] += 1
            continue
        copy = path.read_bytes()
        diff = changed(x, json.loads(copy))
        counts["exact" if copy == data else "changed" if diff else "format_only"] += 1
        if diff:
            keys.update(diff)
            if any(k in diff for k in ("instruction", "config", "evaluator")):
                counts["instruction_setup_or_evaluator_changed"] += 1
    return dict(revision=REV, task_set_sha256=TASK_SHA, tasks=len(names), counts=counts, fields=keys)


if __name__ == "__main__":
    parser = argparse.ArgumentParser()
    parser.add_argument("repo", type=Path, help="Local clone with the pinned tree and JSON files")
    parser.add_argument("local", type=Path, help="Local evaluation_examples/examples directory")
    args = parser.parse_args()
    print(json.dumps(compare(args.repo, args.local), indent=2))
