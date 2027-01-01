"""Read-only hints for the pill's existing skill library. Never issue actions or retain inputs."""

from collections import Counter
from contextlib import closing
import json
import os
from pathlib import Path
import re
import sqlite3
from time import monotonic

from .ranking import REVIEW_WINDOW, needs_review


def _read(path: Path, query: str, args: tuple):
    # This optional hint is on the confirmation path. Bound both lock waits and scans.
    if os.environ.get("FREEFALL_PM_HINTS") == "0":
        return []
    try:
        if not path.is_file() or path.is_symlink():
            return []
        with closing(sqlite3.connect(path.absolute().as_uri() + "?mode=ro", uri=True, timeout=0.05)) as db:
            db.execute("PRAGMA trusted_schema=OFF")
            deadline = monotonic() + 0.05
            db.set_progress_handler(lambda: int(monotonic() >= deadline), 1000)
            return db.execute(query, args).fetchall()
    except (sqlite3.Error, ValueError, OSError, OverflowError):
        return []


def duplicate_hint(path, scope, steps):
    """The caller supplies the same value-free template used by Library.publish."""
    rows = _read(
        path,
        """SELECT DISTINCT r.name,r.version FROM revision r
           JOIN lookup l ON (r.scope,r.name,r.version)=(l.scope,l.name,l.version)
           WHERE r.scope=? AND json_extract(r.body,'$[0]')=json(?) LIMIT 2""",
        (scope, json.dumps(steps, ensure_ascii=False)),
    )
    if not rows:
        return ""
    if len(rows) > 1:
        return "本应用已有多个技能与草稿步骤相同。可取消并在技能菜单核对。"
    name, version = rows[0]
    if not isinstance(name, str) or not re.fullmatch(r"[\w -]{1,24}", name) or type(version) is not int or version < 1:
        return ""
    return f"本应用已有相同步骤的技能「{name} v{version}」。可取消并核对是否需要另行发布。"


def history_hint(path, scope, name, version):
    """Show observations on the pinned revision, including incomplete attempts."""
    rows = _read(
        path,
        """SELECT status FROM skill_run WHERE scope=? AND name=? AND version=?
           ORDER BY started DESC,rowid DESC LIMIT ?""",
        (scope, name, version, REVIEW_WINDOW),
    )
    if not rows:
        return ""
    counts = Counter(row[0] for row in rows)
    titles = {"verified": "已核验", "failed": "失败", "unknown": "未知", "running": "未结束", "cancelled": "取消"}
    if counts.keys() - titles.keys():
        return ""
    summary = " · ".join(f"{label} {counts[k]}" for k, label in titles.items() if counts[k])
    text = f"本版本最近 {len(rows)} 次调用　{summary}"
    settled = [s for (s,) in rows if s not in ("running", "cancelled")]
    if needs_review(settled):
        text += "\n多次结果未知，建议取消并重新核验。"
    elif counts["unknown"] or counts["running"]:
        text += "\n有调用尚未确认结果，请先核对是否已生效。"
    return text
