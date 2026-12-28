"""Small local DAG interpreter. Text lives only in one in-memory preview."""

from collections import Counter
from contextlib import closing
from dataclasses import dataclass, field
from graphlib import TopologicalSorter, CycleError
import json
import os
from pathlib import Path
import re
import sqlite3
import stat
import threading
import time
import uuid

from screen_control.core import Refused


@dataclass(frozen=True)
class Contract:
    inputs: tuple[str, ...]
    output: str
    label: str
    version: int = 1


CATALOG = {
    "text.read_selection": Contract((), "text", "读取选区"),
    "text.generate": Contract((), "text", "本机创作"),
    "text.transform": Contract(("text",), "text", "处理原文"),
    "editor.open_new": Contract((), "editor", "新建记事本空白页"),
    "editor.insert": Contract(("editor", "text"), "editor_receipt", "写入并核验"),
    "file.create_text": Contract(("text",), "file_receipt", "新建 TXT 并核验"),
}


@dataclass(frozen=True)
class Node:
    id: str
    op: str
    refs: tuple[str, ...] = ()
    instruction: str = field(default="", repr=False)


@dataclass(frozen=True)
class Scope:
    source: str
    outputs: frozenset[str]


@dataclass(frozen=True)
class Graph:
    scope: Scope
    nodes: tuple[Node, ...]
    final: str
    steps: tuple[int, ...] = ()
    goal: str = field(default="", repr=False)

    def checked(self):
        """Check every producer, including the ones that would otherwise be unused."""
        if not 1 <= len(self.nodes) <= 12 or not isinstance(self.nodes, tuple):
            raise Refused("计划需要 1 至 12 个节点")
        nodes = {n.id: n for n in self.nodes}
        if len(nodes) != len(self.nodes) or self.final not in nodes:
            raise Refused("节点重复或缺少最终文本")
        producers = {"original": "text.generate", "input": "$input", "selection": "text.read_selection"}
        scope = self.scope
        if (
            scope.source not in producers
            or not isinstance(scope.outputs, frozenset)
            or not scope.outputs <= {"editor", "file"}
        ):
            raise Refused("无效的来源或交付要求")
        outputs = {"$input": "text"} if scope.source == "input" else {}
        for n in self.nodes:
            if (
                not re.fullmatch(r"[a-z][a-z0-9_]{0,23}", n.id)
                or n.op not in CATALOG
                or not isinstance(n.refs, tuple)
                or not isinstance(n.instruction, str)
            ):
                raise Refused("能力或引用无效")
            if n.op in ("text.generate", "text.transform"):
                if not n.instruction.strip() or len(n.instruction) > 400:
                    raise Refused("缺少有效处理要求")
            elif n.instruction:
                raise Refused("执行节点禁止携带自由文本指令")
            outputs[n.id] = CATALOG[n.op].output
        if outputs[self.final] != "text":
            raise Refused("最终产物必须是文本")
        deps = {}
        for n in self.nodes:
            if tuple(outputs.get(ref) for ref in n.refs) != CATALOG[n.op].inputs:
                raise Refused("引用缺失或类型不匹配")
            deps[n.id] = set(n.refs) - {"$input"}
            if n.op in ("editor.insert", "file.create_text") and n.refs[-1] != self.final:
                raise Refused("交付的不是预览稿")
        try:
            ordered = [nodes[k] for k in TopologicalSorter(deps).static_order()]
        except CycleError:
            raise Refused("计划存在循环依赖") from None
        required = Counter()
        if "editor" in scope.outputs:
            required.update(["editor.open_new", "editor.insert"])
        if "file" in scope.outputs:
            required.update(["file.create_text"])
        cursor = self.final
        while cursor != "$input":
            step = nodes[cursor]
            required[step.op] += 1
            if step.op != "text.transform":
                break
            cursor = step.refs[0]
        root = nodes[cursor].op if cursor != "$input" else cursor
        if root != producers[scope.source] or Counter(n.op for n in ordered) != required:
            raise Refused("来源、步骤或交付与要求不符")
        # No desktop activation before all text is ready and approved.
        pure = tuple(n for n in ordered if outputs[n.id] == "text")
        actions = tuple(
            sorted((n for n in ordered if outputs[n.id] != "text"), key=lambda n: n.op == "file.create_text")
        )
        return pure, actions


@dataclass(frozen=True)
class Preview:
    run: str
    graph: Graph
    text: str = field(repr=False)
    selection: object = field(repr=False, default=None)
    guard: object = field(default=None, repr=False, compare=False)


def check_text(value):
    if (
        not isinstance(value, str)
        or not value.strip()
        or not value.isprintable()
        or len(value.encode("utf-16-le")) > 512
    ):
        raise Refused("正文应为 1 至 256 个可打印字符，请缩短要求或重新生成")
    return value


def check_path(path, *, allow_existing=False):
    if not isinstance(path, Path) or not path.is_absolute() or path.suffix.casefold() != ".txt":
        raise Refused("请选择本机新 TXT 文件")
    if (
        ".." in path.parts
        or str(path).startswith(("\\\\", "//"))
        or ":" in str(path)[len(path.anchor) :]
        or (os.name == "nt" and (os.path.isreserved(path) if hasattr(os.path, "isreserved") else path.is_reserved()))
        or not path.name.isprintable()
    ):
        raise Refused("不支持该路径")
    if os.name == "nt":
        import ctypes

        if ctypes.windll.kernel32.GetDriveTypeW(str(path.anchor)) != 3:
            raise Refused("请使用本机固定磁盘")
    if (
        not path.parent.is_dir()
        or (
            os.path.lexists(path)
            and not (
                allow_existing
                and path.is_file()
                and not path.is_symlink()
                and not getattr(path.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            )
        )
        or any(
            p.is_symlink() or getattr(p.lstat(), "st_file_attributes", 0) & stat.FILE_ATTRIBUTE_REPARSE_POINT
            for p in path.parents
        )
    ):
        raise Refused("文件已存在或目录不可用，请更换目录或文件名")


def create_file(path, text):
    check_path(path)
    payload = text.encode("utf-8")
    try:
        with path.open("xb") as stream:
            stream.write(payload)
    except FileExistsError:
        raise Refused("目标已存在，拒绝覆盖") from None
    with path.open("rb") as saved:
        if saved.read(len(payload) + 1) != payload:
            raise OSError("readback mismatch")


def check_stop(stop):
    if stop.is_set():
        raise Refused("已停止，不再派发")


@dataclass(frozen=True)
class GuardedStop:
    stop: object
    guard: object

    def is_set(self):
        try:
            self.guard()
        except Refused:
            return True
        return self.stop.is_set()

    def wait(self, timeout):
        return self.is_set() or self.stop.wait(timeout) or self.is_set()


class Runtime:
    """One current preview per caller. The ledger never persists body, prompt or path."""

    def __init__(self, path, adapter):
        from .recovery import initialize

        self.path = path
        self.io = adapter
        self.current = None
        self.lock = threading.RLock()
        with closing(sqlite3.connect(path)) as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS node(
                run TEXT,id TEXT,op TEXT,version INTEGER,refs TEXT,state TEXT,updated REAL,
                PRIMARY KEY(run,id))""")
            initialize(db)

    def states(self, run):
        with closing(sqlite3.connect(self.path)) as db:
            return dict(db.execute("SELECT id,state FROM node WHERE run=?", (run,)))

    def _mark(self, run, n, state):
        with closing(sqlite3.connect(self.path)) as db, db:
            db.execute("UPDATE node SET state=?,updated=? WHERE run=? AND id=?", (state, time.time(), run, n.id))

    def _execute(self, run, n, fn):
        self._mark(run, n, "started")
        try:
            result = fn()
        except Refused:
            self._mark(run, n, "blocked")
            raise
        except Exception as exc:
            uncertain = CATALOG[n.op].output != "text"
            self._mark(run, n, "unknown" if uncertain else "failed")
            error = "结果未知，请核对，未重试" if uncertain else "处理失败，未交付"
            raise Refused(f"{CATALOG[n.op].label} · {error} · {type(exc).__name__}") from None
        self._mark(run, n, "verified")
        return result

    def preview(self, graph, stop, *, provided="", _early=None, _guard=None):
        with self.lock:
            self.current = None
            pure, actions = graph.checked()
            if _early and pure[0] != _early[0]:
                raise Refused("先行节点与批准目标或规划不一致")
            check_stop(stop)
            if (graph.scope.source == "input") != bool(provided.strip()) or len(provided) > 800:
                raise Refused("原文缺失、过长或与选择的来源不符")
            run = uuid.uuid4().hex
            with closing(sqlite3.connect(self.path)) as db, db:
                db.executemany(
                    "INSERT INTO node VALUES(?,?,?,?,?,?,?)",
                    (
                        (run, n.id, n.op, CATALOG[n.op].version, json.dumps(n.refs), "waiting", time.time())
                        for n in pure + actions
                    ),
                )
            values = {"$input": provided}
            selection = None

            def compute(n):
                nonlocal selection
                if n.op == "text.read_selection":
                    selection = _early[1] if _early else self.io.select()
                    if not selection or not selection[-1].strip() or len(selection[-1]) > 800:
                        raise Refused("选区为空或超过 800 字符")
                    return selection[-1]
                if _early and _early[0] == n:
                    return check_text(_early[1])
                if n.op == "text.generate":
                    return check_text(self.io.create(n.instruction))
                return check_text(self.io.transform(values[n.refs[0]], n.instruction))

            for n in pure:
                check_stop(stop)
                if _guard:
                    _guard()
                values[n.id] = self._execute(run, n, lambda step=n: compute(step))
            check_stop(stop)
            if _guard:
                _guard()
            self.current = Preview(run, graph, check_text(values[graph.final]), selection, _guard)
            return self.current

    def deliver(self, p, stop, *, approved, path=None, gate=None, skip_existing=False, timeout=30):
        from .recovery import begin

        with self.lock:
            if approved is not True or self.current is not p or p is None:
                raise Refused("授权不匹配，预览已失效或已使用")
            if p.guard:
                p.guard()
                stop = GuardedStop(stop, p.guard)
            _, actions = p.graph.checked()
            check_stop(stop)
            if not actions or ("file" in p.graph.scope.outputs) != (path is not None):
                raise Refused("本次没有对应的交付目标")
            if path is not None:
                check_path(path, allow_existing=skip_existing is True)
            self.current = None
            if p.selection is not None and self.io.select() != p.selection:
                raise Refused("选中内容或对象已改变，请重新预览")
            if p.guard:
                p.guard()
            return begin(self, p, actions, stop, path, gate, skip_existing, timeout)
