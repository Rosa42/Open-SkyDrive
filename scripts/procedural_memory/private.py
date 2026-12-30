"""Fail closed before the three CLIs open any private SQLite files.

The namespace belongs to the local user. Keep checks separate from the
executor so a standalone recorder never needs to import desktop control.
"""

from contextlib import redirect_stderr
from io import StringIO
from pathlib import Path
import stat

from freefall import private_dir

_LIBRARY = ("traces.sqlite", "catalog.sqlite", "reviews.sqlite", "learner.sqlite", "effects.sqlite")
_SCREEN = ("screen.sqlite3",)


def _reject():
    raise PermissionError("private database location cannot be verified")


def _inspect(path):
    if path.is_symlink():
        _reject()
    try:
        info = path.lstat()
    except FileNotFoundError:
        # A legitimate transaction may have removed a transient journal.
        return None
    if getattr(info, "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT:
        _reject()
    return info


def _identity(root: Path, screen):
    # Do not resolve links or modify ACLs before checking every ancestor.
    root = root.absolute()
    if root.drive.startswith("\\\\") or root.parent == root:
        _reject()
    for directory in (*reversed(root.parents), root):
        info = _inspect(directory)
        if info is None:
            return None
        if not stat.S_ISDIR(info.st_mode):
            _reject()
    identity = (info.st_dev, info.st_ino)
    names = _SCREEN if screen else _LIBRARY
    # Include rollback journals, WAL/SHM and random SQLite super-journal names.
    prefixes = tuple(name + "-" for name in names)
    for path in root.iterdir():
        name = path.name.casefold()
        if name in names or name.startswith(prefixes):
            entry = _inspect(path)
            if entry is not None and (not stat.S_ISREG(entry.st_mode) or entry.st_nlink != 1):
                _reject()
    return identity


def protect(root: Path, *, screen=False, required=()):
    before = _identity(root, screen)
    # An existing deployment is mandatory for execution. Never apply ACLs
    # to an unrelated folder after a mistyped --directory argument.
    if required and (before is None or not all((root / name).is_file() for name in required)):
        _reject()
    label = "Freefall screen control" if screen else "procedural memory"
    # Freefall's general helper may only warn if a Windows ACL call
    # fails. Do not log its diagnostic, which can contain private paths.
    with redirect_stderr(StringIO()) as diagnostics:
        private_dir.ensure_private_dir(root, label)
    if diagnostics.getvalue():
        _reject()
    after = _identity(root, screen)
    if after is None or before is not None and before != after:
        _reject()
    return after


def recheck(root: Path, identity, *, screen=False):
    """Recheck after waiting for foreground consent or another learner cycle."""
    if identity is None or _identity(root, screen) != identity:
        _reject()
