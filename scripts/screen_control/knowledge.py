"""Bounded, local interaction hints. No action, state transition or confirmation is stored here."""

from dataclasses import dataclass, replace
from functools import lru_cache
import json
from pathlib import Path
import re
from typing import TYPE_CHECKING
import unicodedata

from .core import Refused, Window

if TYPE_CHECKING:
    from .loop import Step
    from .scene import Element

DATA = Path(__file__).with_name("app_knowledge.json")
# A catalog edit must not silently grant arbitrary named clicks.
BUTTONS = {"common.preview": {"预览", "preview"}, "browser.tabs": {"新建标签页", "新建选项卡", "new tab"}}
APPS = {
    "browser": (("chrome.exe", "msedge.exe", "brave.exe"), ("chrome_widgetwin_1",)),
    "explorer": (("explorer.exe",), ("cabinetwclass", "explorewclass")),
    "notepad": (("notepad.exe",), ("notepad",)),
    "codex": (("codex.exe", "opencode.exe"), ("chrome_widgetwin_1",)),
    "code": (("code.exe", "cursor.exe"), ("chrome_widgetwin_1",)),
    "excel": (("excel.exe",), ("xlmain",)),
    "word": (("winword.exe",), ("opusapp",)),
    "terminal": (("windowsterminal.exe",), ("cascadia_hosting_window_class",)),
}
TITLES = {
    "common": "通用交互",
    "browser": "浏览器",
    "explorer": "资源管理器",
    "dialog": "系统对话框",
    "notepad": "记事本",
    "codex": "编码助手",
    "code": "代码编辑器",
    "excel": "Excel",
    "word": "Word",
    "terminal": "终端",
}


def normalize(text):
    return unicodedata.normalize("NFKC", text).strip().casefold()


def scope_of(w):
    from .skills import scope_for

    try:
        import pywintypes
    except ImportError:
        return ""
    try:
        return scope_for(w)
    except (OSError, Refused, ImportError, pywintypes.error):
        return ""


def profile(scope):
    exe, _, klass = normalize(scope).partition("/")
    if exe and klass == "#32770":
        return "dialog"
    if exe == "firefox.exe" and klass == "mozillawindowclass":
        return "browser"
    for name, (processes, classes) in APPS.items():
        if exe in processes and klass in classes:
            return name
    return "common"


@dataclass(frozen=True)
class Rule:
    id: str
    keys: tuple
    note: str
    verify: str
    related: tuple = ()
    concept: str = ""
    role: str = ""
    names: tuple = ()

    @property
    def app(self):
        return self.id.split(".")[0]


def load(path):
    doc = json.loads(path.read_text(encoding="utf-8"))
    if set(doc) != {"version", "rules"} or doc["version"] != 1:
        raise ValueError("unsupported knowledge version")
    entries = []
    seen = set()
    for raw in doc["rules"]:
        r = Rule(**{k: tuple(v) if isinstance(v, list) else v for k, v in raw.items()})
        if not re.fullmatch(r"[a-z]+\.[a-z_]+", r.id) or r.app not in TITLES or r.id in seen:
            raise ValueError("invalid rule identity")
        seen.add(r.id)
        if not r.keys or any(not isinstance(items, tuple) for items in (r.keys, r.related, r.names)):
            raise ValueError("invalid terms")
        for text in (r.note, r.verify, *r.keys, *r.related, *r.names):
            if not isinstance(text, str) or not text.strip() or len(text) > 100 or not text.isprintable():
                raise ValueError("invalid description")
        if r.concept or r.names or r.role:
            if not r.names or r.role not in {"edit", "button"} or not re.fullmatch(r"[\w]{1,24}", r.concept):
                raise ValueError("invalid concept")
            if r.role == "button" and not {normalize(n) for n in r.names} <= BUTTONS.get(r.id, set()):
                raise ValueError("not a supported button")
        entries.append(r)
    return tuple(entries)


@lru_cache(maxsize=1)
def rules():
    try:
        return load(DATA)
    except (OSError, TypeError, ValueError, KeyError, AttributeError):
        return ()


def applicable(scope):
    app = profile(scope)
    return tuple(r for r in rules() if r.app in ("common", app))


def recall(scope, goal, kind=""):
    query = normalize(goal)
    default = {"set": "common.entry", "type": "common.focus", "invoke": "common.action", "wait": "common.wait"}.get(
        kind
    )
    ranked = []
    for r in applicable(scope):
        hits = {normalize(word) for word in r.keys + r.names + (r.concept,) if word and normalize(word) in query}
        if hits or r.id == default:
            score = (bool(hits), r.app != "common", max(map(len, hits), default=0), len(hits))
            ranked.append((score, r))
    return tuple(r for _, r in sorted(ranked, key=lambda pair: pair[0], reverse=True)[:3])


def context(hits):
    lines = []
    for r in hits[:3]:
        line = f"{TITLES[r.app]} · {r.note} 核验时{r.verify}"
        if len("\n".join([*lines, line])) <= 320:
            lines.append(line)
    return "\n".join(lines)


def describe(scope, goal):
    hits = recall(scope, goal)
    if not hits:
        hits = tuple(sorted(applicable(scope), key=lambda r: r.app == "common")[:3])
    concepts = ["@" + r.concept for r in applicable(scope) if r.concept]
    if not hits:
        return "本机常识库不可用。可按控件原名操作或看屏。"
    return (
        TITLES[profile(scope)]
        + " · 交互提示，实际状态以当前画面为准\n\n"
        + context(hits)
        + "\n\n可查询的控件概念\n"
        + "、".join(concepts)
        + "\n单步示例「填写 @输入框 为 demo」。须有唯一匹配的实时控件。"
    )


@dataclass(frozen=True)
class Binding:
    scope: str
    rule: str
    requested: "Step"
    step: "Step"
    item: "Element"
    window: Window

    def check(self, step, snap):
        if step != self.step or resolve(scope_of(snap.frame.target), self.requested, snap) != self:
            raise Refused("窗口、概念或控件已变化，重新预览后再操作")


def resolve(scope, step, snap):
    """Resolve only an explicit semantic request against real UIA evidence before approval."""
    role = {"set": "edit", "invoke": "button"}.get(step.kind)
    hits = [r for r in applicable(scope) if r.concept and r.role == role and "@" + r.concept == step.label]
    if not scope or not snap.uia or len(hits) != 1:
        raise Refused("应用、控件概念或操作不匹配，请看屏核对")
    rule = hits[0]
    names = {normalize(s) for s in rule.names}
    matches = [e for e in snap.items if e.role == role and normalize(e.label) in names]
    if len(matches) != 1 or not matches[0].allowed or not matches[0].key or matches[0].source != "uia":
        raise Refused("没有唯一可用的 UIA 控件，请看屏核对")
    item = matches[0]
    return Binding(scope, rule.id, step, replace(step, label=item.label), item, snap.frame.target)
