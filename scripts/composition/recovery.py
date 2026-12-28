"""Durable delivery suffix. Reconstruct prerequisites from trusted node rows, never from a new model answer."""

from contextlib import closing, nullcontext
from dataclasses import astuple, dataclass, field
from hashlib import sha256
import json
from pathlib import Path
import sqlite3
import time

from screen_control.core import Refused, Window
from screen_control.workflow import exclusive
from screen_control.foreground import foreground
from .engine import CATALOG, Node, check_stop, check_path, check_text, create_file

OPEN, WRITE, FILE = "editor.open_new", "editor.insert", "file.create_text"
UNRESOLVED = ("started", "unknown")
FINISHED = ("verified", "skipped")


@dataclass(frozen=True)
class Gate:
    window: Window
    label: str = field(repr=False)


@dataclass(frozen=True)
class Ticket:
    run: str
    revision: int
    states: dict
    actions: dict
    selection: bool
    waiting: bool
    optional: bool
    changes: int


def initialize(db):
    db.execute("CREATE TABLE IF NOT EXISTS graph_proof(run TEXT PRIMARY KEY, digest TEXT)")
    db.execute("""CREATE TABLE IF NOT EXISTS delivery(
        run TEXT PRIMARY KEY, revision INTEGER, changes INTEGER, body TEXT, dest TEXT,
        selection TEXT, gate TEXT, optional INTEGER, page TEXT, action_id TEXT,
        status TEXT, updated REAL)""")
    db.execute("""CREATE TABLE IF NOT EXISTS revision(
        run TEXT, rev INTEGER, operation TEXT, updated REAL, PRIMARY KEY(run,rev))""")


def fingerprint(run, value):
    if value is None:
        return None
    return sha256((run + json.dumps(value, default=astuple, ensure_ascii=False)).encode()).hexdigest()


def graph_digest(run, graph, dest, gate, optional):
    return fingerprint(
        run,
        (
            graph.scope.source,
            sorted(graph.scope.outputs),
            graph.final,
            graph.nodes,
            graph.steps,
            graph.goal,
            dest,
            gate,
            int(optional),
        ),
    )


def _ticket(db, run):
    row = db.execute(
        "SELECT revision,selection,gate,optional,changes FROM delivery WHERE run=? AND status='active'", (run,)
    ).fetchone()
    if not row:
        raise Refused("任务已完成、已取消或不存在")
    states, actions = {}, {}
    for key, op, version, state in db.execute("SELECT id,op,version,state FROM node WHERE run=?", (run,)):
        if op != "wait.label" and (op not in CATALOG or CATALOG[op].version != version):
            raise Refused("能力版本已改变，请核对原任务")
        states[key] = state
        if op in (OPEN, WRITE, FILE):
            actions[op] = key
    return Ticket(run, row[0], states, actions, bool(row[1]), bool(row[2]), bool(row[3]), row[4])


def pending(rt):
    with closing(sqlite3.connect(rt.path)) as db:
        db.execute("BEGIN")
        return [
            _ticket(db, run)
            for (run,) in db.execute("SELECT run FROM delivery WHERE status='active' ORDER BY updated DESC")
        ]


def _guard(db, ticket):
    current = _ticket(db, ticket.run)
    if current != ticket:
        raise Refused("进度已变化，请刷新任务")
    return current


def cancel(rt, ticket, *, approved=False):
    if approved is not True:
        raise Refused("取消需要明确确认")
    with exclusive(rt.path, ticket.run), closing(sqlite3.connect(rt.path)) as db, db:
        db.execute("BEGIN IMMEDIATE")
        _guard(db, ticket)
        db.execute("UPDATE delivery SET status='cancelled' WHERE run=?", (ticket.run,))


def begin(rt, p, actions, stop, path, gate, optional, timeout):
    if type(optional) is not bool or (optional and p.graph.scope.outputs != frozenset({"editor", "file"})):
        raise Refused("跳过已有 TXT 只能用于明确要求的双交付")
    if gate is not None and (
        not isinstance(gate, Gate)
        or gate.window != rt.io.window
        or not gate.label.strip()
        or not gate.label.isprintable()
        or len(gate.label) > 80
    ):
        raise Refused("等待条件缺失或目标不一致")
    with exclusive(rt.path, p.run):
        with closing(sqlite3.connect(rt.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            expected = {
                (n.id, n.op, CATALOG[n.op].version, json.dumps(n.refs), "waiting" if n in actions else "verified")
                for n in p.graph.nodes
            }
            if set(db.execute("SELECT id,op,version,refs,state FROM node WHERE run=?", (p.run,))) != expected:
                raise Refused("预览节点或版本已变化，请重新预览")
            dest = fingerprint(p.run, str(path)) if path else None
            condition = fingerprint(p.run, gate)
            db.execute(
                "INSERT INTO delivery VALUES(?,1,0,?,?,?,?,?,NULL,NULL,'active',?)",
                (
                    p.run,
                    fingerprint(p.run, p.text),
                    dest,
                    fingerprint(p.run, p.selection),
                    condition,
                    optional,
                    time.time(),
                ),
            )
            db.execute("INSERT INTO revision VALUES(?,1,'approved',?)", (p.run, time.time()))
            db.execute(
                "INSERT INTO graph_proof VALUES(?,?)", (p.run, graph_digest(p.run, p.graph, dest, condition, optional))
            )
            if gate:
                db.execute("INSERT INTO node VALUES(?, '$gate','wait.label',1,'[]','waiting',?)", (p.run, time.time()))
            t = _ticket(db, p.run)
            if t.actions != {n.op: n.id for n in actions}:
                raise Refused("交付计划不一致")
        return _drive(rt, t, p.text, path, stop, gate, timeout, None, fingerprint(p.run, p.selection))


def _read_page(raw):
    if not raw:
        raise Refused("原空白页无法绑定，请核对后重新选择")
    window, editor = json.loads(raw)
    return Window(*window), editor


def _receipt(rt, aid):
    log = getattr(rt.io, "journal_path", None)
    if not isinstance(log, Path) or not log.is_file():
        return None
    with closing(sqlite3.connect(log)) as db:
        try:
            return db.execute("SELECT status,hwnd,pid,started,kind FROM action WHERE id=?", (aid,)).fetchone()
        except sqlite3.Error as exc:
            raise Refused("无法核对原动作记录，停止恢复") from exc


def resume(
    rt, ticket, stop, *, text=None, path=None, approved=False, rebind=False, retarget=False, gate=None, timeout=30
):
    if approved is not True or type(rebind) is not bool or type(retarget) is not bool:
        raise Refused("恢复需要确认内容和目标")
    check_stop(stop)
    with exclusive(rt.path, ticket.run):
        with closing(sqlite3.connect(rt.path)) as db, db:
            db.execute("BEGIN IMMEDIATE")
            t = _guard(db, ticket)
            run = t.run
            body, dest, selection, condition, raw, aid = db.execute(
                "SELECT body,dest,selection,gate,page,action_id FROM delivery WHERE run=?", (run,)
            ).fetchone()
            if fingerprint(run, check_text(text)) != body:
                raise Refused("请重新提供完全一致的批准稿，不能替换为新稿")
            if fingerprint(run, gate) != condition or (gate and gate.window != rt.io.window):
                raise Refused("请回到原窗口并提供原等待条件")

            def state(op):
                return t.states.get(t.actions.get(op))

            page = _read_page(raw) if raw else None
            if state(OPEN) in UNRESOLVED or state(FILE) in UNRESOLVED:
                raise Refused("启动或文件写入结果未知，请人工核对，不重放")
            expected = f"{run}.{t.actions.get(WRITE)}"
            receipt = _receipt(rt, expected) if WRITE in t.actions else None
            if state(WRITE) in ("waiting", "blocked") and receipt is not None:
                raise Refused("未执行步骤已有外部回执，停止恢复")
            if state(WRITE) in UNRESOLVED:
                if (
                    not page
                    or expected != aid
                    or receipt != ("verified", page[0].hwnd, page[0].pid, page[0].started, "type")
                ):
                    raise Refused("记事本写入结果未知，请先核对，不重放")
                db.execute(
                    "UPDATE node SET state='verified',updated=? WHERE run=? AND id=?",
                    (time.time(), run, t.actions[WRITE]),
                )
                t = _ticket(db, run)
            if rebind and (state(WRITE) not in ("waiting", "blocked") or state(OPEN) != "verified"):
                raise Refused("只能重建未写入的空白页")
            if retarget and state(FILE) not in ("waiting", "blocked"):
                raise Refused("只能修改未写入的文件目标")
            changed = bool(rebind or retarget)
            if changed and t.changes >= 2:
                raise Refused("已达两次局部修订上限，请接管")
            if dest:
                if path is None:
                    raise Refused("请重新选择 TXT 文件路径")
                if not retarget and fingerprint(run, str(path)) != dest:
                    raise Refused("文件路径已变化，请明确批准修改去向")
                if state(FILE) not in FINISHED:
                    check_path(path, allow_existing=t.optional)
            elif path is not None:
                raise Refused("不允许增加交付目标")
            if rebind:
                page = None
                db.execute("UPDATE node SET state='waiting' WHERE run=? AND id=?", (run, t.actions[OPEN]))
            elif state(OPEN) == "verified" and state(WRITE) != "verified":
                if not page or rt.io.inspect_page(page) != "empty":
                    raise Refused("原窗口或空白页变化，已暂停。可确认新建空白页")
            if selection and fingerprint(run, rt.io.select()) != selection:
                raise Refused("原选区已变化，停止恢复")
            check_stop(stop)
            operation = (
                "rebind+retarget"
                if rebind and retarget
                else "rebind"
                if rebind
                else "retarget"
                if retarget
                else "resume"
            )
            db.execute(
                "UPDATE delivery SET revision=revision+1,changes=changes+?,dest=?,page=?,updated=? WHERE run=?",
                (changed, fingerprint(run, str(path)) if path else None, None if rebind else raw, time.time(), run),
            )
            db.execute("INSERT INTO revision VALUES(?,?,?,?)", (run, t.revision + 1, operation, time.time()))
            t = _ticket(db, run)
        return _drive(rt, t, text, path, stop, gate, timeout, page, selection)


def _wait(rt, t, stop, gate, timeout):
    start = time.monotonic()
    deadline = start + min(300, timeout)
    actual = hasattr(type(rt.io), "monitor")
    epoch = f"{t.run}.{t.revision}"
    with rt.io.monitor(gate.window, epoch) if actual else nullcontext(rt.io.observe) as observe:
        while time.monotonic() < deadline:
            check_stop(stop)
            snap = observe(gate.window, stop, start, deadline)
            snap.frame.fresh(gate.window, epoch)
            if snap.frame.taken > start and time.monotonic() < deadline and snap.contains(gate.label):
                check_stop(stop)
                rt._mark(t.run, Node("$gate", "wait.label"), "verified")
                return
            stop.wait(min(0.2, max(0, deadline - time.monotonic())))
    raise Refused("等待超时，未派发。可用「恢复组合」继续")


def _drive(rt, t, text, path, stop, gate, timeout, page, selection):
    states = t.states
    run = t.run
    if gate and states["$gate"] != "verified":
        _wait(rt, t, stop, gate, timeout)
        if selection and fingerprint(run, rt.io.select()) != selection:
            raise Refused("等待期间选区已变化，请重新核对")
    editor_pending = WRITE in t.actions and states[t.actions[WRITE]] not in FINISHED
    with foreground() if editor_pending else nullcontext():
        return _apply(rt, t, text, path, stop, page)


def _apply(rt, t, text, path, stop, page):
    states = t.states
    run = t.run
    if page and states.get(t.actions.get(WRITE)) != "verified" and hasattr(type(rt.io), "activate_page"):
        check_stop(stop)
        rt.io.activate_page(page)
    for op in (OPEN, WRITE, FILE):
        key = t.actions.get(op)
        if not key or states[key] in FINISHED:
            continue
        if states[key] not in ("waiting", "blocked"):
            raise Refused("节点未决，不自动补发")
        check_stop(stop)
        node = Node(key, op)
        if op == OPEN:
            page = rt._execute(run, node, lambda: rt.io.open_editor(stop))
            if isinstance(page, tuple) and len(page) == 2 and isinstance(page[0], Window) and isinstance(page[1], int):
                raw = json.dumps((astuple(page[0]), page[1]))
                with closing(sqlite3.connect(rt.path)) as db, db:
                    db.execute("UPDATE delivery SET page=? WHERE run=?", (raw, run))
        elif op == WRITE:
            aid = f"{run}.{key}"
            if _receipt(rt, aid) is not None:
                raise Refused("写入动作已有回执，不重复派发")
            with closing(sqlite3.connect(rt.path)) as db, db:
                db.execute("UPDATE delivery SET action_id=? WHERE run=?", (aid, run))

            def write(page=page, aid=aid):
                if hasattr(type(rt.io), "insert_tracked"):
                    result = rt.io.insert_tracked(page, text, stop, aid)
                else:
                    result = rt.io.insert(page, text, stop)
                if result.status == "blocked":
                    raise Refused(result.message)
                if result.status != "verified":
                    raise OSError("unconfirmed write")

            rt._execute(run, node, write)
        else:
            if t.optional:
                check_path(path, allow_existing=True)
                if path.is_file():
                    rt._mark(run, node, "skipped")
                    continue
            rt._execute(run, node, lambda: create_file(path, text))
    with closing(sqlite3.connect(rt.path)) as db, db:
        db.execute("UPDATE delivery SET status='complete',updated=? WHERE run=?", (time.time(), run))
    return rt.states(run)
