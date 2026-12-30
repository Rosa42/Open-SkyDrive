"""Check local artifacts against their allowlist and the original workspace snapshot."""
from hashlib import sha256
from subprocess import check_output

from run import HERE, OUT, ROOT, TMP, FILES, check_lock, read


def git(*args):
    return check_output(["git", *args], cwd=ROOT, encoding="utf8").splitlines()


def main():
    if not __debug__:
        raise RuntimeError("Run without -O")
    check_lock()
    code = set(FILES) | {"README.md", "frozen.json", "verify.py", "diagram.py", "scope.py"}
    for directory, allowed in [(HERE, code), (OUT, {"REPORT.md", "result.json", "timeline.png"})]:
        assert set(f.name for f in directory.iterdir()) == allowed, directory
        assert all(f.is_file() and f.resolve().parent == directory for f in directory.iterdir())
    assert all(p.resolve().is_relative_to(TMP) for p in TMP.rglob("*"))
    data = read(OUT/"result.json")
    assert data["study"] == HERE.name == OUT.name == TMP.name
    if not (TMP/"before.json").exists():
        print("Artifacts OK. No local initial status snapshot for workspace comparison.")
        return
    baseline = read(TMP/"before.json")
    assert git("rev-parse", "HEAD") == [baseline["head"]]
    assert git("branch", "--show-current") == [baseline["branch"]]
    for source in baseline["sources"]:
        assert sha256((ROOT/source["file"]).read_bytes()).hexdigest().upper() == source["sha256"]
    changes = set(git("status", "--porcelain=v1", "-uall")) ^ set(baseline["status"])
    siblings = []
    prefixes = tuple(d.relative_to(ROOT).as_posix()+"/" for d in (HERE, OUT, TMP))
    parallel = tuple(f"{d.parent.relative_to(ROOT).as_posix()}/{name}/"
                     for d in (HERE, OUT) for name in ("02-memory", "03-value", "04-intervention"))
    for line in sorted(changes):
        if line[3:].startswith(prefixes):
            assert line.startswith("?? "), line
        elif line[3:].startswith(parallel):
            siblings.append(line)
        else:
            raise AssertionError("Additional workspace change: "+line)
    print("Scope OK:", len(code), "code/docs, 3 outputs,", len(baseline["sources"]), "source hashes intact.")
    print("Separate sibling study status changes:", len(siblings), "(not attributed to this run)")


if __name__ == "__main__":
    main()
