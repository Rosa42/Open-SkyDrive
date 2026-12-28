"""Read-only historical check. No GitHub write, live model call, or untrusted checkout."""

import os
from pathlib import Path
import re
import subprocess
import sys
from tempfile import TemporaryDirectory

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from freefall.tasks.repair import RepairJournal, Scope
from freefall.tasks.repair_git import Checkout
from freefall.tasks.repair_pilot import Pilot, Build, Draft, require
from freefall.tasks.repair_github import GitHub, association, gh

ROOT = Path(__file__).resolve().parents[1]
BASE = "74376a0c8ae463b12d0c2ee184cace17cc6621bc"
HEAD = "a8277fbfa4aafdaa7d1c2fd91c9f634700c8ba75"
S = Scope(
    "audit-1",
    "1",
    "2026-12-27T10:08:57Z",
    "Rosa42/Open-SkyDrive",
    "fix/1-compound-search",
    "main",
    "archive",
    "pinned-commit",
    "local-pinned-18",
)


class Archive(GitHub):
    def ci(self, s, head):
        require(s == S and head == HEAD)
        return self.evidence

    def verify_existing(self, s):
        # Existing drafts predate the run marker. Never feed this to forge.verified.
        row = gh(f"repos/{s.repo}/pulls/4")
        require(self.parse(s, row) == Draft("4", s.repo, s.branch, s.target, HEAD, ""))
        require(row["base"]["sha"] == BASE and association(row.get("body"), s.issue))
        require(self.refs(s) == (HEAD, BASE) and self.issue(s) == self.ticket)
        return row["html_url"]


def run():
    with TemporaryDirectory() as tmp:
        work = Path(tmp) / "archive"
        env = {
            k: v
            for k, v in os.environ.items()
            if not k.upper().startswith(("GH_", "GIT_", "GITHUB_", "OPENCODE_", "OPENAI_"))
        }
        env.update(
            PYTHONUTF8="1",
            PYTHONDONTWRITEBYTECODE="1",
            PYTHONPATH=os.pathsep.join([str(work / "scripts"), str(work / "src")]),
            GIT_CONFIG_GLOBAL=os.devnull,
            GIT_CONFIG_NOSYSTEM="1",
            GIT_TERMINAL_PROMPT="0",
        )

        def call(argv, cwd=work):
            return subprocess.run(
                argv,
                cwd=cwd,
                env=env,
                capture_output=True,
                encoding="utf8",
                check=True,
                stdin=subprocess.DEVNULL,
                timeout=90,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            )

        objects = call(
            [
                "git",
                "-c",
                f"safe.directory={ROOT.as_posix()}",
                "rev-parse",
                "--path-format=absolute",
                "--git-path",
                "objects",
            ],
            ROOT,
        ).stdout.strip()
        call(["git", "init", "--template=", str(work)], ROOT)
        info = work / ".git" / "objects" / "info"
        info.mkdir(exist_ok=True)
        (info / "alternates").write_text(Path(objects).as_posix() + "\n", encoding="utf8", newline="\n")
        call(["git", "switch", "-c", S.branch, BASE])
        checkout = Checkout(S.repo, work)
        journal = RepairJournal(Path(tmp) / "audit.db")
        journal.start(S)
        forge = Archive()
        forge.ticket = forge.issue(S)
        pilot = Pilot(journal, S, checkout, forge)

        def replay(s, ticket, co):
            require(s == S and ticket == forge.ticket and co.head(s) == BASE)
            call(["git", "merge", "--ff-only", HEAD])

        require(pilot.start(replay).phase == "WAIT_AGENT")
        state = pilot.finish(S.session, S.turn)
        require(state.phase == "TEST" and state.head == HEAD and state.base == BASE)
        print("Pinned worktree and real issue matched", flush=True)
        tests = call([sys.executable, "-m", "unittest", "discover", "-s", "scripts", "-p", "test_*.py"])
        require(re.search(r"Ran 18 tests? in ", tests.stderr) and tests.stderr.strip().endswith("OK"))
        forge.evidence = Build(S.suite, HEAD, "local-unittest", 1, "pass")
        require(pilot.poll().phase == "REVIEW")
        print("Local pinned suite passed 18/18", flush=True)
        check = gh(f"repos/{S.repo}/commits/{HEAD}/check-runs")
        print("Hosted check runs:", check["total_count"], flush=True)
        url = forge.verify_existing(S)
        require(pilot.state().phase == "REVIEW")
        print("EXISTING_DRAFT_VERIFIED", url, "(historical audit only, no new request)")


if __name__ == "__main__":
    if sys.argv[1:] != ["--read-existing"]:
        raise SystemExit("Use --read-existing to inspect the public demonstration issue and draft.")
    run()
