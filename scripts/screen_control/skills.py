"""Versioned, parameter-only desktop skills. The model has no access to the DB."""

from contextlib import closing
import ctypes
from dataclasses import dataclass, replace
import json
from pathlib import Path
import sqlite3
import time

import guide_index
from local_guides import SENSITIVE, RISK, check_name
from local_llama import LocalError
from .loop import Step, norm
from .core import Refused


def exact_alias(path, target, task):
    from .windows import bind

    try:
        with closing(sqlite3.connect(path.as_uri() + "?mode=ro", uri=True, timeout=0.1)) as db:
            return bool(
                db.execute(
                    "SELECT 1 FROM lookup WHERE scope=? AND term=?", (scope_for(bind(*target)), norm(task))
                ).fetchone()
            )
    except Exception:
        return False


def scope_for(w):
    import win32api
    from ctypes import wintypes as wt
    from .windows import bind

    if bind(w.hwnd, w.pid) != w:
        raise Refused("应用已变更")
    handle = win32api.OpenProcess(0x1000, False, w.pid)
    path = ctypes.create_unicode_buffer(32768)
    size = wt.DWORD(len(path))
    try:
        if not ctypes.windll.kernel32.QueryFullProcessImageNameW(wt.HANDLE(int(handle)), 0, path, ctypes.byref(size)):
            raise Refused("无法识别应用")
    finally:
        handle.Close()
    return norm(Path(path.value).name + "/" + w.klass)


def safe_field(text):
    if (
        not isinstance(text, str)
        or not text.strip()
        or len(text) > 256
        or not text.isprintable()
        or SENSITIVE.search(text)
        or RISK.search(text)
    ):
        raise Refused("名称、结果或参数不符合技能范围")
    return text


def template(steps):
    if not 1 <= len(steps) <= 12:
        raise Refused("技能需要 1 至 12 步")
    rows = []
    for s in steps:
        if s.kind not in ("set", "type", "invoke"):
            raise Refused("技能动作不支持")
        safe_field(s.label)
        if s.kind == "invoke":
            safe_field(s.expect)
        rows.append((s.kind, s.label, s.expect if s.kind == "invoke" else ""))
    return tuple(rows)


@dataclass(frozen=True)
class Skill:
    scope: str
    name: str
    version: int
    steps: tuple[Step, ...]

    @property
    def slots(self):
        return tuple(s.label for s in self.steps if s.kind != "invoke")

    def bind(self, values):
        if len(values) != len(self.slots):
            raise Refused("请提供与输入框匹配的参数")
        args = iter(values)
        return tuple(replace(s, text=safe_field(next(args))) if s.kind != "invoke" else s for s in self.steps)


class Library:
    def __init__(self, path):
        self.path = path
        with closing(self.connect()) as db:
            db.executescript("""
            CREATE TABLE IF NOT EXISTS revision(
              scope TEXT, name TEXT, version INTEGER, body TEXT, created REAL,
              PRIMARY KEY(scope,name,version));
            CREATE TABLE IF NOT EXISTS lookup(
              scope TEXT, term TEXT, name TEXT, version INTEGER,
              PRIMARY KEY(scope,term));
            CREATE TABLE IF NOT EXISTS skill_run(
              id TEXT PRIMARY KEY, scope TEXT, name TEXT, version INTEGER, started REAL, status TEXT);
            """)

    def connect(self):
        return sqlite3.connect(self.path, timeout=2)

    def publish(self, scope, name, steps, aliases=(), *, new_only=False):
        try:
            terms = {norm(check_name(safe_field(a))) for a in (name, *aliases)}
        except LocalError as exc:
            raise Refused(str(exc)) from exc
        name = norm(name.strip())
        body = json.dumps([template(steps), sorted(terms)], ensure_ascii=False)
        with closing(self.connect()) as db, db:
            db.execute("BEGIN IMMEDIATE")
            row = db.execute(
                "SELECT version,body FROM revision WHERE scope=? AND name=? ORDER BY version DESC LIMIT 1",
                (scope, name),
            ).fetchone()
            version = row[0] if row else 0
            if row and new_only:
                raise Refused("已有同名技能，请换一个名字")
            if not row or row[1] != body:
                version += 1
                db.execute("INSERT INTO revision VALUES (?,?,?,?,?)", (scope, name, version, body, time.time()))
                db.execute("DELETE FROM lookup WHERE scope=? AND name=?", (scope, name))
                try:
                    db.executemany("INSERT INTO lookup VALUES(?,?,?,?)", ((scope, t, name, version) for t in terms))
                except sqlite3.IntegrityError:
                    raise Refused("该技能名或别名已被使用") from None
        return self.load(scope, name, version)

    def load(self, scope, name, version):
        with closing(self.connect()) as db:
            row = db.execute(
                "SELECT body FROM revision WHERE scope=? AND name=? AND version=?", (scope, name, version)
            ).fetchone()
        if not row:
            raise Refused("技能版本不存在")
        steps = tuple(Step(kind, label, expect=expect) for kind, label, expect in json.loads(row[0])[0])
        template(steps)
        return Skill(scope, name, version, steps)

    def active(self, scope):
        with closing(self.connect()) as db:
            return {
                term: (name, version)
                for term, name, version in db.execute(
                    "SELECT term,name,version FROM lookup WHERE scope=? ORDER BY term", (scope,)
                )
            }

    def resolve(self, scope, query, *, fuzzy=False):
        query = norm(safe_field(query).strip())
        with closing(self.connect()) as db:
            pair = db.execute("SELECT name,version FROM lookup WHERE scope=? AND term=?", (scope, query)).fetchone()
        if not pair and fuzzy:
            library = self.active(scope)
            options = guide_index.Index(library).search(query)
            if options:
                try:
                    pair = library.get(guide_index.select(query, options))
                except LocalError as exc:
                    raise Refused("本机模型未选择技能") from exc
        if not pair:
            raise Refused("当前应用没有匹配的技能")
        return self.load(scope, *pair)

    def begin(self, skill, run):
        with closing(self.connect()) as db, db:
            try:
                db.execute(
                    "INSERT INTO skill_run VALUES(?,?,?,?,?,'running')",
                    (run, skill.scope, skill.name, skill.version, time.time()),
                )
            except sqlite3.IntegrityError:
                raise Refused("该次技能调用已登记") from None

    def finish(self, run, status):
        if status not in ("verified", "failed", "unknown", "cancelled"):
            raise ValueError("invalid status")
        with closing(self.connect()) as db, db:
            return (
                db.execute("UPDATE skill_run SET status=? WHERE id=? AND status='running'", (status, run)).rowcount == 1
            )

    def stats(self, skill):
        key = (skill.scope, skill.name, skill.version)
        with closing(self.connect()) as db:
            created = db.execute("SELECT created FROM revision WHERE scope=? AND name=? AND version=?", key).fetchone()[
                0
            ]
            n, success, ended, last = db.execute(
                """SELECT count(*),sum(status='verified'),sum(status!='running'),max(started)
                     FROM skill_run WHERE scope=? AND name=? AND version=?""",
                key,
            ).fetchone()
        return n, success / ended if ended else None, created, last

    def run(self, skill, args, control, view, w, epoch, run):
        if scope_for(w) != skill.scope:
            raise Refused("应用与技能绑定不一致")
        steps = skill.bind(args)
        self.begin(skill, run)
        try:
            receipts = control.run(steps, view, w, epoch, run_id=run)
        except Exception:
            self.finish(run, "unknown" if control.journal.pending(w) else "failed")
            raise
        self.finish(run, "verified")
        return receipts
