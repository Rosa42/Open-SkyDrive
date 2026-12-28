"""Trusted read-only Git evidence. Never fetch, checkout or run an agent."""

from __future__ import annotations

from dataclasses import dataclass
import os
from pathlib import Path
import re
import subprocess

from .repair import Decision, Receipt, RepairJournal, Scope


class Unconfirmed(RuntimeError):
    """No reliable local evidence. Keep the workflow at its current step."""


@dataclass(frozen=True)
class Checkout:
    """Bind a registered repository ID to an explicitly trusted worktree root."""

    repository: str
    path: Path

    def _read(self, *args: str) -> str:
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_TERMINAL_PROMPT="0", GIT_OPTIONAL_LOCKS="0", GIT_NO_LAZY_FETCH="1", GIT_NO_REPLACE_OBJECTS="1")
        try:
            return subprocess.run(
                ["git", "--no-pager", "-c", "core.fsmonitor=false", *args],
                cwd=self.path,
                env=env,
                stdin=subprocess.DEVNULL,
                capture_output=True,
                encoding="utf8",
                check=True,
                timeout=5,
                creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
            ).stdout.strip()
        except (OSError, UnicodeError, subprocess.SubprocessError) as exc:
            raise Unconfirmed("cannot verify local Git checkout") from exc

    def head(self, scope: Scope) -> str:
        if self.repository != scope.repo or scope.branch == scope.target:
            raise Unconfirmed("repository or branch not allocated to this task")
        if Path(self._read("rev-parse", "--show-toplevel")).resolve() != self.path.resolve():
            raise Unconfirmed("not the registered worktree root")
        ref = "refs/heads/" + scope.branch
        if self._read("symbolic-ref", "HEAD") != ref:
            raise Unconfirmed("different branch")
        head = self._read("rev-parse", "--verify", "HEAD^{commit}")
        if self._read("status", "--porcelain=v1", "--untracked-files=normal"):
            raise Unconfirmed("worktree has uncommitted changes")
        if self._read("symbolic-ref", "HEAD") != ref or self._read("rev-parse", "--verify", ref) != head:
            raise Unconfirmed("checkout changed during observation")
        return head

    def reconcile(self, journal: RepairJournal, scope: Scope) -> Decision | None:
        """Advance only on a clean checkout and actual committed tree changes."""
        state = journal.read(scope.run)
        head = self.head(scope)
        if state.phase == "PREPARE":
            kind = "git.ready"
        elif state.phase == "CHECK_DIFF":
            if not re.fullmatch(r"[a-f0-9]{40}(?:[a-f0-9]{24})?", state.base):
                raise Unconfirmed("missing trusted base commit")
            self._read("merge-base", "--is-ancestor", state.base, head)
            if not self._read("diff", "--no-ext-diff", "--no-textconv", "--name-only", state.base, head, "--"):
                raise Unconfirmed("no committed file changes")
            if self.head(scope) != head:
                raise Unconfirmed("commit changed during diff")
            kind = "git.diff"
        elif state.head and head != state.head:
            kind = "git.changed"
        else:
            return None
        return journal.apply(scope, Receipt(f"local:{kind}:{head}", kind, head=head))
