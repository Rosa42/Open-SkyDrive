"""Pure routing and durable once-only dispatch. No screenshots or user text on disk."""

from contextlib import closing
from dataclasses import dataclass, field
from pathlib import Path
import sqlite3
import time
import traceback
import uuid


class Refused(Exception):
    """A known failure before dispatch. Only use fixed public messages here."""


@dataclass(frozen=True)
class Window:
    hwnd: int
    pid: int
    started: int
    klass: str


@dataclass(frozen=True)
class Frame:
    target: Window
    rect: tuple[int, int, int, int]
    epoch: str
    seq: int
    taken: float
    image: object = field(repr=False, compare=False)
    desktop: bool = False

    def point(self, x, y, width, height):
        if not (0 <= x < width and 0 <= y < height):
            raise Refused("请在截图内选择目标")
        w, h = self.image.size
        return (x * w // width, y * h // height)

    def screen(self, point):
        l, t, r, b = self.rect
        x, y = point
        if self.image.size != (r - l, b - t) or not (0 <= x < r - l and 0 <= y < b - t):
            raise Refused("坐标或缩放不一致，请重新取景")
        return l + x, t + y

    def fresh(self, target, epoch, limit=2):
        if self.target != target or self.epoch != epoch or not 0 <= time.monotonic() - self.taken <= limit:
            raise Refused("画面已过期，请刷新后重选")


@dataclass(frozen=True)
class Grounding:
    """Extra evidence required by an approved adaptive desktop step."""

    box: tuple[int, int, int, int]
    child: int


@dataclass(frozen=True)
class Request:
    target: Window
    kind: str
    point: tuple[int, int] | None = None
    text: str = field(default="", repr=False)
    label: str = field(default="", repr=False)
    action_id: str = field(default_factory=lambda: uuid.uuid4().hex)
    runtime: tuple = ()
    grounding: Grounding | None = None


@dataclass(frozen=True)
class Result:
    status: str
    route: str
    message: str


MOUSE = {"click", "double", "right", "up", "down"}
KEYS = {"return", "tab", "escape", "backspace", "left", "right_arrow", "up_arrow", "down_arrow"}
STATE = {"minimize", "restore"}


def validate(req):
    if req.kind not in MOUSE | KEYS | STATE | {"type", "set", "invoke"}:
        raise Refused("未知动作")
    if req.kind in ("type", "set") and (not req.text or len(req.text) > 256 or not req.text.isprintable()):
        raise Refused("仅支持 1 至 256 个可打印字符，提交请单独执行")
    if req.kind in ("invoke", "set") and not req.label.strip():
        raise Refused("请填写目标控件名")
    if req.kind in MOUSE and req.point is None:
        raise Refused("请先在画面上选点")


def match_ocr(lines, label):
    matches = [v for v in lines if v["text"].strip().casefold() == label.strip().casefold()]
    if len(matches) != 1 or not 0.90 <= matches[0]["confidence"] <= 1:
        raise Refused("OCR 未找到唯一高置信目标，请在实时画面选点")
    l, t, r, b = matches[0]["box"]
    if not (0 <= l < r and 0 <= t < b):
        raise Refused("OCR 返回了无效区域")
    return (int((l + r) / 2), int((t + b) / 2))


def check_patch(frame, current, point, *, bounds=None):
    if frame.target != current.target or frame.rect != current.rect or frame.desktop != current.desktop:
        raise Refused("窗口位置或大小已变化，请重选")
    x, y = point
    frame.screen(point)
    current.screen(point)
    w, h = frame.image.size
    box = (max(0, x - 32), max(0, y - 24), min(w, x + 33), min(h, y + 25))
    if frame.image.crop(box).tobytes() != current.image.crop(box).tobytes():
        raise Refused("目标区域已变化，请在实时画面重新选点")
    if bounds is not None and frame.image.crop(bounds).tobytes() != current.image.crop(bounds).tobytes():
        raise Refused("已确认控件的画面已改变")


class Journal:
    def __init__(self, path: Path):
        self.path = path
        with closing(self.connect()) as db:
            db.execute("""CREATE TABLE IF NOT EXISTS action(
                id TEXT PRIMARY KEY, hwnd INTEGER, pid INTEGER, started INTEGER, kind TEXT,
                route TEXT, status TEXT, created REAL, elapsed_ms INTEGER)""")
            db.execute("""CREATE UNIQUE INDEX IF NOT EXISTS outstanding
                ON action(hwnd,pid,started) WHERE status IN ('pending','unknown','sent')""")

    def connect(self):
        return sqlite3.connect(self.path, timeout=1, isolation_level=None)

    def claim(self, req, route):
        validate(req)
        w = req.target
        with closing(self.connect()) as db:
            try:
                db.execute(
                    "INSERT INTO action VALUES(?,?,?,?,?,?,'pending',?,NULL)",
                    (req.action_id, w.hwnd, w.pid, w.started, req.kind, route, time.time()),
                )
            except sqlite3.IntegrityError:
                raise Refused("动作已登记或上次操作待核对，不重复执行") from None

    def finish(self, action_id, status, elapsed):
        if status not in {"verified", "unknown", "sent", "blocked"}:
            raise ValueError("bad terminal status")
        with closing(self.connect()) as db:
            return (
                db.execute(
                    "UPDATE action SET status=?,elapsed_ms=? WHERE id=? AND status='pending'",
                    (status, round(elapsed * 1000), action_id),
                ).rowcount
                == 1
            )

    def pending(self, w):
        with closing(self.connect()) as db:
            return db.execute(
                """SELECT id,kind,status FROM action WHERE hwnd=? AND pid=? AND started=?
                AND status IN ('pending','unknown','sent')""",
                (w.hwnd, w.pid, w.started),
            ).fetchone()

    def reviewed(self, w, action_id):
        # Human review permits a new intent. It is never evidence of verified success.
        with closing(self.connect()) as db:
            return (
                db.execute(
                    """UPDATE action SET status='reviewed' WHERE id=? AND hwnd=? AND pid=? AND started=?
                AND status IN ('pending','unknown','sent')""",
                    (action_id, w.hwnd, w.pid, w.started),
                ).rowcount
                == 1
            )

    def confirm(self, w, action_id):
        with closing(self.connect()) as db:
            return (
                db.execute(
                    "UPDATE action SET status='verified' WHERE id=? AND hwnd=? AND pid=? AND started=? AND status='sent'",
                    (action_id, w.hwnd, w.pid, w.started),
                ).rowcount
                == 1
            )


def execute(req, journal, prepare, stopped):
    """Plan may degrade before claim. After the dispatch boundary there is no retry."""
    start = time.monotonic()
    route = "local"
    try:
        validate(req)
        if stopped():
            raise Refused("已停止")
        route, guard, send, verify = prepare()
        if send is None:
            return Result("verified", route, "已读回目标状态，无需重复操作")
        guard()
        journal.claim(req, route)
    except Refused as e:
        return Result("blocked", route, str(e))
    except Exception as e:
        stage = traceback.extract_tb(e.__traceback__)[-1].name
        return Result("blocked", route, f"准备失败，未执行 · {type(e).__name__} ({stage})")
    dispatched = False
    try:
        guard()
        if stopped():
            raise Refused("已停止")
        dispatched = True
        send()
        if verify is None:
            result = Result("sent", route, "已派发，请核对实际结果")
        elif verify():
            # Grounded actions and memory plans require a separate reader. Keep
            # the window reserved until Journal.confirm succeeds in that reader.
            result = (
                Result("sent", route, "等候独立读回")
                if req.grounding or getattr(req, "memory_fence", None) is not None
                else Result("verified", route, "目标状态已读回")
            )
        else:
            result = Result("unknown", route, "读回不一致，请核对，未重试")
    except Exception as e:
        result = Result(
            "unknown" if dispatched else "blocked",
            route,
            ("可能已执行，请核对 · " if dispatched else "未执行 · ")
            + (str(e) if isinstance(e, Refused) else type(e).__name__),
        )
    try:
        if journal.finish(req.action_id, result.status, time.monotonic() - start):
            return result
    except sqlite3.Error:
        pass
    return Result("unknown", route, "记录未能更新，请核对，未重试")
