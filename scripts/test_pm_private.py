"""Storage preflight on isolated directories. No window or model access."""

import json
from pathlib import Path
import stat
import sys
from types import SimpleNamespace
from unittest.mock import Mock

import pytest

from freefall import private_dir
from procedural_memory import __main__ as cli, windows_source as source
from procedural_memory.contract import Profile, STATES


@pytest.fixture
def folder(tmp_path, monkeypatch):
    root = tmp_path / "library"
    root.mkdir()
    monkeypatch.setattr(private_dir, "ensure_private_dir", Mock())
    return root


def test_management_does_not_continue_or_disclose_failed_acl_check(folder, capsys):
    private_dir.ensure_private_dir.side_effect = lambda *_: print("private-path", file=sys.stderr)
    assert cli.main(["--directory", str(folder), "sessions"]) != 0
    out, err = capsys.readouterr()
    assert not out and "private-path" not in err and not list(folder.iterdir())


def test_recorder_never_starts_on_acl_warning(folder, tmp_path, monkeypatch, capsys):
    private_dir.ensure_private_dir.side_effect = lambda *_: print("private-path", file=sys.stderr)
    profile = Profile(
        "sample.exe/form", "1" * 32, "validate", ("Input",), ("Run",), {k: k.title() for k in STATES[:-1]}
    )
    path = tmp_path / "profile.json"
    path.write_text(json.dumps(profile.as_dict()), encoding="utf-8")
    monkeypatch.setattr(source, "record_window", Mock())
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)
    with pytest.raises(PermissionError):
        source.main(
            ["--profile", str(path), "--directory", str(folder), "--hwnd", "123", "--mode", "demo", "--consent"]
        )
    assert "private-path" not in capsys.readouterr().err
    assert not list(folder.iterdir())
    source.record_window.assert_not_called()


@pytest.mark.parametrize(
    "name",
    [
        "catalog.sqlite",
        "traces.sqlite-journal",
        "effects.sqlite-shm",
        "reviews.sqlite-wal",
        "learner.sqlite",
        "catalog.sqlite-mj4A5B6C",
        "TRACES.sqlite-JOURNAL",
    ],
)
def test_management_rejects_database_or_sidecar_hardlinks_before_open(folder, tmp_path, name):
    other = tmp_path / "other"
    other.write_bytes(b"independent")
    (folder / name).hardlink_to(other)
    assert cli.main(["--directory", str(folder), "sessions"]) != 0
    private_dir.ensure_private_dir.assert_not_called()
    assert [p.name for p in folder.iterdir()] == [name]
    assert other.read_bytes() == b"independent"


@pytest.mark.parametrize("target", ["parent", "root", "file", "sidecar"])
def test_windows_reparse_points_before_acl_mutation(folder, monkeypatch, target):
    from procedural_memory.private import protect

    db = folder / "traces.sqlite"
    suffix = folder / "traces.sqlite-wal"
    db.touch()
    suffix.touch()
    hit = {"parent": folder.parent, "root": folder, "file": db, "sidecar": suffix}[target]
    actual = Path.lstat

    def get(path):
        if path == hit:
            return SimpleNamespace(st_mode=actual(path).st_mode, st_file_attributes=stat.FILE_ATTRIBUTE_REPARSE_POINT)
        return actual(path)

    monkeypatch.setattr(Path, "lstat", get)
    with pytest.raises(PermissionError):
        protect(folder)
    private_dir.ensure_private_dir.assert_not_called()


def test_directory_change_during_check_is_rejected(folder, monkeypatch):
    from procedural_memory.private import protect

    old = folder.with_name("previous")

    def swap(*_):
        folder.rename(old)
        folder.mkdir()

    private_dir.ensure_private_dir.side_effect = swap
    with pytest.raises(PermissionError):
        protect(folder)


@pytest.mark.parametrize(
    "name", ["screen.sqlite3", "screen.sqlite3-journal", "screen.sqlite3-wal", "screen.sqlite3-shm"]
)
def test_shared_journal_and_companions_are_protected(folder, tmp_path, name):
    from procedural_memory.private import protect

    other = tmp_path / "other"
    other.touch()
    (folder / name).hardlink_to(other)
    with pytest.raises(PermissionError):
        protect(folder, screen=True)
    private_dir.ensure_private_dir.assert_not_called()


def test_existing_normal_files_and_unrelated_names_work(folder):
    from procedural_memory.private import protect, recheck

    (folder / "effects.sqlite").touch()
    (folder / "reviews.sqlite-journal").touch()
    (folder / "unrelated.log").mkdir()
    identity = protect(folder)
    private_dir.ensure_private_dir.assert_called_once_with(folder, "procedural memory")
    recheck(folder, identity)
    (folder / "catalog.sqlite").mkdir()
    with pytest.raises(PermissionError):
        recheck(folder, identity)


def test_real_junction_parent_cannot_redirect_to_sibling(folder, tmp_path):
    from procedural_memory.private import protect

    link = tmp_path / "visible"
    if sys.platform == "win32":
        import _winapi

        _winapi.CreateJunction(str(folder), str(link))
    else:
        link.symlink_to(folder, target_is_directory=True)
    with pytest.raises(PermissionError):
        protect(link / "new")
    private_dir.ensure_private_dir.assert_not_called()
    assert list(folder.iterdir()) == []


def test_pause_then_hardlink_before_recorder_transaction(folder, tmp_path, monkeypatch, capsys):
    path = tmp_path / "approved.json"
    profile = Profile(
        "sample.exe/form", "1" * 32, "validate", ("Input",), ("Run",), {k: k.title() for k in STATES[:-1]}
    )
    path.write_text(json.dumps(profile.as_dict()), encoding="utf-8")
    monkeypatch.setattr(sys.stdin, "isatty", lambda: True)
    monkeypatch.setattr(sys.stdout, "isatty", lambda: True)

    def after_pause(store, *args, **kw):
        (tmp_path / "unexpected").hardlink_to(folder / "traces.sqlite")
        store.sessions()

    monkeypatch.setattr(source, "record_window", after_pause)
    with pytest.raises(PermissionError):
        source.main(
            ["--profile", str(path), "--directory", str(folder), "--hwnd", "123", "--mode", "demo", "--consent"]
        )


@pytest.mark.parametrize(
    "extra",
    [
        ["--seconds", "private-path"],
        ["--parent", "private-path"],
        ["--mode", "private-path"],
        ["--directory", "private-path", "--invalid"],
    ],
)
def test_recorder_parser_never_prints_mistyped_sensitive_options(extra, capsys):
    with pytest.raises(SystemExit) as err:
        source.main(
            ["--profile", "unused", "--directory", "unused", "--hwnd", "123", "--mode", "demo", "--consent", *extra]
        )
    assert err.value.code == 2 and "private-path" not in capsys.readouterr().err
