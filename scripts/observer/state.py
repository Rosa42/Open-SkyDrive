"""Interpret narrow UIA evidence. Only a contiguous busy -> idle edge can release a wait."""

from dataclasses import dataclass

LABELS = {
    "unknown": "证据不足",
    "running": "正在运行",
    "approval": "需要审批",
    "error": "检测到错误",
    "idle": "界面空闲",
    "returned": "已回到空闲，结果待核验",
    "changed": "窗口或会话已切换",
    "focus": "请切回目标窗口",
    "timeout": "等待超时",
    "stale": "观察中断",
    "checking": "正在确认状态",
    "stopped": "已停止",
    "failed": "感知异常",
}
BLOCKED = {"approval", "error", "changed", "timeout", "stale", "failed"}

# Use whole control names only. Never treat chat text or a word in a conversation title as a signal.
NAMES = {
    "run": (
        "停止",
        "停止生成",
        "停止响应",
        "停止回答",
        "停止运行",
        "中断",
        "中断任务",
        "stop",
        "stop generating",
        "stop response",
        "stop streaming",
        "interrupt",
        "interrupt turn",
        "stop turn",
    ),
    "send": ("发送", "发送消息", "提交消息", "send", "send message", "submit message"),
    "voice": ("开启语音聊天", "开始语音聊天", "start voice chat", "start voice mode"),
    "queue": ("加入队列", "排队", "排队发送", "queue", "queue message", "steer", "引导"),
    "approve": (
        "允许一次",
        "仅此一次",
        "始终允许",
        "批准",
        "允许",
        "同意并继续",
        "allow once",
        "allow",
        "approve",
        "approve once",
        "approve this session",
        "yes, proceed",
        "是，继续",
        "同意",
    ),
    "deny": ("拒绝", "拒绝请求", "不允许", "deny", "reject", "decline", "不批准"),
    "retry": ("重试", "重试生成", "retry", "try again", "重新连接", "reconnect"),
}
LOOKUP = {s: k for k, values in NAMES.items() for s in values}


@dataclass(frozen=True)
class Frame:
    state: str
    session: tuple = ()
    # Monotonic time at start of acquisition, never a wall-clock timestamp.
    at: float = 0


def classify(signals, visual=None):
    if "approve" in signals or "deny" in signals or "dialog" in signals:
        return "approval"
    if "retry" in signals or "failure" in signals:
        return "error"
    if "queue" in signals or "run" in signals:
        return "running"
    if "busy" in signals or visual == "busy":
        return "checking"
    if ("send" in signals or "voice" in signals) and visual != "conflict":
        return "idle"
    return "unknown"


class Edge:
    """Require a stable run and a new, continuously observed stable idle in the same session."""

    def __init__(self):
        self.session = None
        self.last = None
        self.armed = False
        self.kind = None
        self.count = 0
        self.since = 0

    def update(self, frame, now):
        if now - frame.at > 1 or frame.at > now:
            return "stale"
        if self.last is not None and (frame.at <= self.last or frame.at - self.last > 1.5):
            return "stale"
        self.last = frame.at
        if frame.session:
            if self.session is not None and frame.session != self.session:
                return "changed"
            self.session = frame.session
        kind = frame.state
        if kind in BLOCKED:
            self.armed = False
            self.kind = None
            return kind
        if not frame.session or kind not in ("running", "idle"):
            self.armed = False
            self.kind = None
            return kind if kind in ("focus", "checking", "unknown") else "unknown"
        if self.kind != kind:
            self.kind, self.count, self.since = kind, 0, frame.at
        self.count += 1
        elapsed = frame.at - self.since
        if kind == "running":
            if self.count >= 2 and elapsed >= 0.25:
                self.armed = True
                return "running"
            return "checking"
        if self.count < 4 or elapsed < 0.95:
            return "checking"
        if self.armed:
            self.armed = False
            return "returned"
        return "idle"
