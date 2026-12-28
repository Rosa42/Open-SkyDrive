"""Reviewed local recipes. Only structural fields and aggregated usage leave a run."""

from contextlib import closing
from dataclasses import dataclass, asdict
from hashlib import sha256
import json
import re
import sqlite3
import time

from .engine import CATALOG, Refused, check_stop
from .planner import BY_ID, SINKS, compile_graph, Intent
from .recovery import fingerprint, graph_digest


@dataclass(frozen=True)
class Recipe:
    source: str
    steps: tuple
    outputs: tuple
    edges: tuple
    wait: bool
    optional: bool
    slots: tuple
    failure: tuple = ("stop_on_change", "reconcile_uncertain")
    version: int = 1

    def answer(self):
        return {"source": self.source, "steps": list(self.steps), "outputs": list(self.outputs)}

    def encode(self):
        return json.dumps(asdict(self), sort_keys=True, separators=(",", ":"))

    @property
    def key(self):
        return sha256(self.encode().encode()).hexdigest()

    def describe(self):
        names = {"original": "新主题", "selection": "新授权选区", "input": "新原文"}
        labels = [names[self.source], *(BY_ID[i].name for i in self.steps)]
        if self.wait:
            labels.append("重新指定窗口及等待词")
        labels.extend(BY_ID[i].name for i in self.outputs)
        if self.optional:
            labels.append("文件存在时跳过")
        return " → ".join(labels) + "\n目标变化即停止，写入不明时核对原交付。"


def extract(graph, wait, optional):
    graph.checked()
    scope = graph.scope
    ids, goal = graph.steps, graph.goal
    outputs = tuple(i for i, name in SINKS.items() if name in scope.outputs)
    if (
        not ids
        or not outputs
        or type(wait) is not bool
        or type(optional) is not bool
        or (optional and len(outputs) != 2)
    ):
        raise Refused("没有可复用的交付")
    edges = tuple((n.id, n.op, CATALOG[n.op].version, n.refs) for n in graph.nodes)
    slots = ["goal", scope.source]
    if wait:
        slots.extend(("window", "condition"))
    if 8 in outputs:
        slots.append("new_page")
    if 9 in outputs:
        slots.append("new_path")
    recipe = Recipe(scope.source, tuple(ids), outputs, edges, wait, optional, tuple(slots))
    canonical = Intent(goal, "", scope, tuple(ids[int(scope.source == "original") :]))
    if compile_graph(canonical, recipe.answer()) != graph:
        raise Refused("流程结构不匹配")
    return recipe


def decode(key, raw):
    try:
        data = json.loads(raw)
        recipe = Recipe(
            data["source"],
            tuple(data["steps"]),
            tuple(data["outputs"]),
            tuple((i, op, v, tuple(refs)) for i, op, v, refs in data["edges"]),
            data["wait"],
            data["optional"],
            tuple(data["slots"]),
        )
        if (
            recipe.key == key
            and raw == recipe.encode()
            and all(CATALOG[op].version == v for _, op, v, _ in recipe.edges)
        ):
            return recipe
    except (ValueError, TypeError, KeyError):
        pass
    raise Refused("技能结构或版本已变化，需要重新审核")


class Store:
    def __init__(self, runtime):
        self.rt = runtime
        with self.connection() as db, db:
            db.execute("""CREATE TABLE IF NOT EXISTS recipe(
                key TEXT PRIMARY KEY, structure TEXT, name TEXT UNIQUE, created REAL)""")
            db.execute("CREATE TABLE IF NOT EXISTS sample(run TEXT PRIMARY KEY, key TEXT)")
            db.execute(
                "CREATE TABLE IF NOT EXISTS invocation(run TEXT PRIMARY KEY, key TEXT, started REAL, success INTEGER)"
            )
            db.execute("CREATE INDEX IF NOT EXISTS calls_by_key ON invocation(key)")

    def connection(self):
        return closing(sqlite3.connect(self.rt.path))

    def _verified(self, db, preview):
        run = preview.run
        row = db.execute(
            """SELECT d.body,d.selection,d.gate,d.optional,p.digest,d.dest,d.action_id FROM delivery d JOIN graph_proof p USING(run)
            WHERE run=? AND status='complete' AND revision=1 AND changes=0""",
            (run,),
        ).fetchone()
        if (
            not row
            or row[:2] != (fingerprint(run, preview.text), fingerprint(run, preview.selection))
            or row[4] != graph_digest(run, preview.graph, row[5], row[2], row[3])
            or row[6] != (f"{run}.write" if "editor" in preview.graph.scope.outputs else None)
        ):
            raise Refused("没有与原稿一致的完整交付回执")
        recipe = extract(preview.graph, row[2] is not None, bool(row[3]))
        expected = {(i, op, v, json.dumps(refs), "verified") for i, op, v, refs in recipe.edges}
        if recipe.wait:
            expected.add(("$gate", "wait.label", 1, "[]", "verified"))
        if set(db.execute("SELECT id,op,version,refs,state FROM node WHERE run=?", (run,))) != expected:
            raise Refused("节点未全部核验或版本不一致")
        return recipe

    def record(self, preview, *, approved=False):
        if approved is not True:
            raise Refused("没有录制授权")
        with self.connection() as db, db:
            db.execute("BEGIN IMMEDIATE")
            recipe = self._verified(db, preview)
            if db.execute("SELECT 1 FROM sample WHERE run=?", (preview.run,)).fetchone():
                raise Refused("本次记录已处理")
            db.execute("INSERT OR IGNORE INTO recipe VALUES(?,?,NULL,NULL)", (recipe.key, recipe.encode()))
            db.execute("INSERT INTO sample VALUES(?,?)", (preview.run, recipe.key))
            return recipe.key

    def drafts(self):
        with self.connection() as db:
            return [key for (key,) in db.execute("SELECT key FROM recipe WHERE name IS NULL ORDER BY rowid DESC")]

    def draft(self, key):
        with self.connection() as db:
            row = db.execute("SELECT structure FROM recipe WHERE name IS NULL AND key=?", (key,)).fetchone()
            if not row:
                raise Refused("草稿已失效")
            return decode(key, row[0])

    def publish(self, key, name, *, approved=False):
        if (
            approved is not True
            or not isinstance(name, str)
            or not re.fullmatch(r"[A-Za-z0-9_\-\u3400-\u9fff]{1,32}", name)
        ):
            raise Refused("请确认审核并使用 1 至 32 个汉字、英文字母、数字、横线或下划线命名")
        raw = self.draft(key).encode()
        with self.connection() as db, db:
            if not db.execute(
                "UPDATE OR IGNORE recipe SET name=?,created=? WHERE key=? AND structure=? AND name IS NULL",
                (name, time.time(), key, raw),
            ).rowcount:
                raise Refused("名称重复或草稿已变化")

    def lookup(self, name):
        with self.connection() as db:
            row = db.execute("SELECT key,structure FROM recipe WHERE name=?", (name,)).fetchone()
            if not row:
                raise Refused("没有此已审核技能")
            return decode(*row)

    def search(self, query=""):
        with self.connection() as db:
            return [
                name
                for (name,) in db.execute(
                    """SELECT name FROM recipe WHERE name IS NOT NULL
                AND instr(lower(name),lower(?))>0 ORDER BY name=? DESC,created DESC LIMIT 20""",
                    (query, query),
                )
            ]

    def stats(self, name):
        with self.connection() as db:
            row = db.execute(
                """SELECT count(i.run),coalesce(avg(i.success),0),r.created,max(i.started)
                FROM recipe r LEFT JOIN invocation i ON i.key=r.key WHERE r.name=? GROUP BY r.key""",
                (name,),
            ).fetchone()
            if not row:
                raise Refused("技能尚未发布")
            return dict(zip(("calls", "success_rate", "created", "last_used"), row))

    def resolve(self, name, request, *, wait=False, optional=False):
        recipe = self.lookup(name)
        answer = recipe.answer()
        if extract(compile_graph(request, answer), wait, optional) != recipe:
            raise Refused("请求和技能前置条件不同")
        return answer

    def deliver(self, name, preview, stop, *, approved=False, path=None, gate=None, skip_existing=False):
        with self.rt.lock:
            if approved is not True or preview is None or self.rt.current is not preview:
                raise Refused("请确认当前预览稿")
            check_stop(stop)
            recipe = self.lookup(name)
            if extract(preview.graph, gate is not None, skip_existing) != recipe:
                raise Refused("交付与审核技能不匹配")
            with self.connection() as db, db:
                if not db.execute(
                    "INSERT OR IGNORE INTO invocation VALUES(?,?,?,0)", (preview.run, recipe.key, time.time())
                ).rowcount:
                    raise Refused("同一交付不能重复调用")
            states = self.rt.deliver(preview, stop, approved=True, path=path, gate=gate, skip_existing=skip_existing)
            if "skipped" not in states.values():
                with self.connection() as db, db:
                    if self._verified(db, preview) != recipe:
                        raise Refused("请检查技能交付回执")
                    db.execute("UPDATE invocation SET success=1 WHERE run=?", (preview.run,))
            return states
