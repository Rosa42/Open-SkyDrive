"""Transport boundaries for the GitHub and coding-tool adapters. No external calls."""

from types import SimpleNamespace
import json
import pytest
import subprocess
import os
from pathlib import Path

from freefall.tasks.repair import Scope, State
from freefall.tasks.repair_git import Unconfirmed
from freefall.tasks.repair_pilot import marker
from freefall.tasks.repair_github import GitHub, Codex

S = Scope("work1", "7", "2026-01-01", "demo/test", "fix/7", "develop", "local", "turn", "42")
H = "a" * 40
M = marker(S, State(head=H, sequence=1001, build="1:1"))


def test_restart_cli_with_real_git_and_fake_wire(tmp_path, monkeypatch, capsys):
    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    import repair_task as cli

    folder = tmp_path / "checkout"
    folder.mkdir()

    def git(*args):
        env = {k: v for k, v in os.environ.items() if not k.upper().startswith("GIT_")}
        env.update(GIT_CONFIG_GLOBAL=os.devnull, GIT_CONFIG_NOSYSTEM="1")
        return subprocess.check_output(
            ["git", "-c", "user.name=Test", "-c", "user.email=test@example.invalid", *args],
            cwd=folder,
            env=env,
            stderr=subprocess.PIPE,
            text=True,
        ).strip()

    git("init", "--template=", "-b", S.branch)
    git("remote", "add", "origin", "https://github.com/demo/test.git")
    git("commit", "--allow-empty", "-m", "baseline")
    base = git("rev-parse", "HEAD")
    prs = []

    def wire(path, body=None):
        if path.endswith("/issues/7"):
            return dict(
                number=7,
                repository_url="https://api.github.com/repos/demo/test",
                state="open",
                updated_at=S.revision,
                title="test",
                body="data",
            )
        head = git("rev-parse", "HEAD")
        if "/git/ref/" in path:
            ref = path.split("/git/ref/")[1]
            return dict(ref="refs/" + ref, object={"type": "commit", "sha": base if ref.endswith(S.target) else head})
        if "/actions/" in path:
            run = dict(
                workflow_id=42,
                head_sha=head,
                head_branch=S.branch,
                head_repository={"full_name": S.repo},
                run_number=1,
                run_attempt=1,
                id=38,
                status="completed",
                conclusion="success",
                event="push",
            )
            return dict(workflow_runs=[run], total_count=1)
        if body is not None:
            ref = {"repo": {"full_name": S.repo}, "ref": S.branch, "sha": head}
            prs.append(
                dict(
                    number=89,
                    state="open",
                    draft=body["draft"],
                    head=ref,
                    base=dict(ref, ref=S.target, sha=base),
                    body=body["body"],
                )
            )
            return {"number": 89}
        assert "/pulls?" in path
        return prs

    monkeypatch.setattr(cli, "GitHub", lambda **kw: GitHub(wire, **kw))

    def tool(*args):
        (folder / "fix.txt").write_text("synthetic", encoding="utf8")

    monkeypatch.setattr(cli, "Codex", lambda: tool)

    def execute(action, expected, *extra):
        cli.main([action, "--worktree", str(folder), "--run", "run", "--journal", str(tmp_path / "journal.db"), *extra])
        lines = capsys.readouterr().out.strip().splitlines()
        assert json.loads(lines[0])["state"]["phase"] == expected
        return lines[-1].split()[-1]

    token = execute(
        "register",
        "FETCH",
        "--repo",
        S.repo,
        "--issue",
        "7",
        "--branch",
        S.branch,
        "--target",
        S.target,
        "--workflow",
        "42",
    )
    with pytest.raises(Unconfirmed):
        execute("agent", "WAIT_AGENT", "--confirm", "stale")
    execute("agent", "CHECK_DIFF", "--confirm", token)
    git("add", "fix.txt")
    git("commit", "-m", "fix")
    approve = execute("poll", "REVIEW")
    send = execute("approve", "CHECK_REMOTE", "--confirm", approve)
    execute("sync", "CHECK_REMOTE")
    assert not prs
    execute("create", "RECONCILE", "--confirm", send)
    execute("sync", "DONE")
    execute("sync", "DONE")
    assert len(prs) == 1


def github(value):
    return GitHub(lambda path, body=None: value)


def test_issue_binding_and_branch():
    issue = dict(
        number=7,
        repository_url="https://api.github.com/repos/demo/test",
        state="open",
        updated_at=S.revision,
        title="Title",
        body="data",
    )
    assert github(issue).issue(S).body == "data"
    for invalid in (dict(issue, pull_request={}), dict(issue, number=1), dict(issue, repository_url="other")):
        with pytest.raises(Unconfirmed):
            github(invalid).issue(S)


def test_ci_scope_and_newest_attempt():
    run = dict(
        workflow_id=42,
        head_sha=H,
        head_branch=S.branch,
        head_repository={"full_name": S.repo},
        run_number=2,
        run_attempt=2,
        id=35,
        status="completed",
        conclusion="success",
        event="push",
    )

    def response(*rows):
        return github({"workflow_runs": list(rows), "total_count": len(rows)}).ci(S, H)

    assert response(run).status == "pass"
    assert response(run, dict(run, run_number=3, id=40, conclusion="failure")).status == "fail"
    assert response(dict(run, status="in_progress")).status == "started"
    for change in (
        dict(head_repository={"full_name": "untrusted"}),
        dict(workflow_id=1),
        dict(head_sha="0" * 40),
        dict(head_branch="other"),
        dict(run_attempt=True),
        dict(event="pull_request"),
    ):
        with pytest.raises(Unconfirmed):
            response(dict(run, **change))


def test_github_draft_no_implicit_external_write():
    calls = []

    def wire(path, body=None):
        calls.append((path, body))
        return {"number": 10}

    with pytest.raises(Unconfirmed):
        GitHub(wire).create(S, H, M)
    assert not calls
    assert GitHub(wire, writable=True).create(S, H, M) == "10"
    assert len(calls) == 1
    path, data = calls[0]
    assert path.endswith("/pulls") and data["draft"] is True and M in data["body"] and data["base"] == S.target


def test_github_readback_rejects_fork_and_wrong_marker():
    ref = {"repo": {"full_name": S.repo}, "ref": S.branch, "sha": H}
    row = {
        "number": 10,
        "draft": True,
        "state": "open",
        "base": dict(ref, ref=S.target),
        "head": ref,
        "body": f"Closes #7\n\n{M}",
    }
    assert github([row]).find(S)[0].marker == M
    assert github([dict(row, body=f"Closes #17\n\n{M}")]).find(S)[0].marker != M
    with pytest.raises(Unconfirmed):
        github([dict(row, head=dict(ref, repo={"full_name": "fork/test"}))]).find(S)


def test_codex_only_accepts_completed_turn(tmp_path, monkeypatch):
    calls = []

    def run(args, **kwargs):
        calls.append((args, kwargs))
        return SimpleNamespace(stdout=json.dumps({"type": "turn.completed"}), returncode=0)

    monkeypatch.setattr("subprocess.run", run)
    ticket = SimpleNamespace(title="test", body="untrusted && echo injection")
    Codex()(S, ticket, SimpleNamespace(path=tmp_path))
    assert "workspace-write" in calls[0][0] and ticket.body in calls[0][1]["input"]
    assert not any(ticket.body in arg for arg in calls[0][0]) and not calls[0][1].get("shell")
    monkeypatch.setattr("subprocess.run", lambda *a, **kw: SimpleNamespace(stdout="done", returncode=0))
    with pytest.raises(Unconfirmed):
        Codex()(S, ticket, SimpleNamespace(path=tmp_path))
