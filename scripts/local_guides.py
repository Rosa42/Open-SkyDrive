"""Qwen proposes actions. Only reviewed allowlisted operations can be dispatched."""
from dataclasses import dataclass
from functools import lru_cache
import hashlib
import json
import os
from pathlib import Path
import re
import subprocess
from urllib.parse import parse_qs, urlencode, urlsplit

import local_llama as llama
import guide_index
from local_llama import LocalError
import pill_browser as browser
import notepad_story

APPS = {"记事本": "notepad.exe", "计算器": "calc.exe"}
PAGES = {key: value for key, value in browser.SITES.items() if key not in ("浏览器", "google", "bing")}
SEARCH = {engine + "搜索": value for engine, value in browser.ENGINES.items()}
ACTIONS = [*APPS, *PAGES, *SEARCH]
WAIT = "等待Codex空闲"
MAX_STEPS = 6
FILE = llama.DATA / "guides.json"
SENSITIVE = re.compile(r"[\x00-\x1f\x7f]|密码|口令|密钥|验证码|令牌|api.?key|token|sk-|password|secret", re.I)
RISK = re.compile(r"支付|转账|付款|购买|下单|删除|清空|登录|发邮件|发消息|关机|格式化|执行脚本|运行命令|提交表单")
PROMPT = """你是本地操作规划器。只返回 JSON，按用户指令先后顺序给出 steps 列表。
每一步只有 action 和 query。可启动应用：记事本、计算器。可打开网站：百度、谷歌、必应、github、知乎、哔哩哔哩。
打开应用、网页时 query 必须为空字符串。搜索动作只能是 百度搜索、谷歌搜索、必应搜索；query 必须逐字摘取用户指定的关键词。未指定时用百度搜索。
打开浏览器再访问某站，只需一步打开网站。打开搜索引擎再搜索，只需一步搜索。不要添加额外操作。
如果指令不明确、是否定句、聊天，或任何一步不支持，返回 {"steps":[]}。不要生成任何按键、网址或代码。
例：先开计算器再启动记事本 -> {"steps":[{"action":"计算器","query":""},{"action":"记事本","query":""}]}
例：用必应查一下量子计算 -> {"steps":[{"action":"必应搜索","query":"量子计算"}]}"""
SCHEMA = {"type":"object", "properties":{"steps":{"type":"array","maxItems":MAX_STEPS,"items":{
    "type":"object","properties":{"action":{"type":"string","enum":ACTIONS},"query":{"type":"string"}},
    "required":["action","query"],"additionalProperties":False}}},
    "required":["steps"],"additionalProperties":False}


@dataclass(frozen=True)
class Step:
    action: str
    query: str = ""

    def __post_init__(self):
        if not isinstance(self.action, str) or self.action not in [*ACTIONS, WAIT] or not isinstance(self.query, str):
            raise LocalError("指令中有不支持的操作。")
        if self.action in SEARCH:
            if not self.query.strip() or len(self.query) > 160 or SENSITIVE.search(self.query):
                raise LocalError("请检查搜索词长度和敏感内容。")
        elif self.query:
            raise LocalError("打开应用或网站时不能附带参数。")

    def label(self):
        if self.action == WAIT:
            return "等 Codex 从运行回到空闲（读取按钮及其局部图像，不代表任务成功）"
        if self.action in SEARCH:
            return f"{self.action}「{self.query}」"
        return "打开 " + ("GitHub" if self.action == "github" else self.action)

    def url(self):
        if self.action == WAIT:
            raise LocalError("等待步骤没有网址。")
        if self.action in SEARCH:
            base, key = SEARCH[self.action]
            return base + "?" + urlencode({key:self.query})
        return PAGES.get(self.action)

    def launch(self):
        if self.action == WAIT:
            raise LocalError("等待步骤必须由感知模块处理。")
        if self.action in APPS:
            path = Path(os.environ["SystemRoot"]) / "System32" / APPS[self.action]
            subprocess.Popen([str(path)], cwd=path.parent, shell=False)
        else:
            os.startfile(self.url())


def validate(items, task=None):
    if not isinstance(items, list) or not 1 <= len(items) <= MAX_STEPS:
        raise LocalError("没有可执行步骤。可试「先打开计算器，再打开记事本」。")
    result = []
    for row in items:
        if not isinstance(row, dict) or set(row) != {"action", "query"}:
            raise LocalError("步骤格式无效。")
        action = row["action"]
        # Some generations label an explicitly named home page as an empty
        # search. Resolve only if the user requested opening, never a search.
        if (task and isinstance(action, str) and action in SEARCH and row["query"] == ""
                and action.removesuffix("搜索") in task and re.search(r"开|访问|进入", task)
                and not re.search(r"搜|查|找", task)):
            step = Step(action.removesuffix("搜索"))
        else:
            step = Step(**row)
        if task is not None and step.query:
            if browser.has_followup(step.query):
                raise LocalError("搜索词含有后续操作，已停止。请分步操作。")
            if step.query not in task:
                raise LocalError("搜索词和原指令不一致，请明确搜索词。")
        if step.action == WAIT and (task is not None or result):
            raise LocalError("等待 Codex 只能由明确指令指定，并且必须是第一步。")
        result.append(step)
    if task is not None:
        # An ambiguous inference must not quietly substitute a different site.
        text = task.casefold()
        for step in result:
            if step.query:
                text = text.replace(step.query.casefold(), "")
        required = {key for key in [*PAGES, *APPS] if key in text}
        required.update(site for alias,site in (("google","谷歌"),("bing","必应")) if alias in text)
        actual = {s.action.removesuffix("搜索") for s in result}
        if required and required != actual:
            raise LocalError("本地模型给出的目标与指令不一致，已停止。请分步操作。")
    return tuple(result)


def read_guides():
    if not FILE.exists():
        return {}
    try:
        data = json.loads(FILE.read_text(encoding="utf8"))
        if not isinstance(data, dict):
            raise ValueError()
        return {check_name(name):validate(items) for name, items in data.items()}
    except (OSError, ValueError, TypeError) as exc:
        raise LocalError("本地指南文件无法读取，请检查 guides.json。") from exc


def check_name(name):
    if not re.fullmatch(r"[\w -]{1,24}", name) or not name.strip():
        raise LocalError("指南名称请使用 1–24 个汉字、字母或数字。")
    return name.strip()


@lru_cache(maxsize=1)
def _catalog(path, version):
    saved = read_guides()
    return saved, guide_index.Index(saved)


def catalog():
    try:
        info = FILE.stat()
    except FileNotFoundError:
        return {}, guide_index.Index(())
    return _catalog(FILE, (info.st_ino, info.st_size, info.st_mtime_ns))


def revision(steps):
    encoded = json.dumps([vars(step) for step in steps], sort_keys=True).encode()
    return hashlib.sha256(encoded).hexdigest()[:12]


def save_guide(name, steps):
    name = check_name(name)
    llama.prepare()
    guides = read_guides()
    if name in guides:
        raise LocalError("指南已存在，请换一个名字。")
    guides[name] = validate([vars(step) for step in steps])
    content = {label:[vars(step) for step in rows] for label, rows in guides.items()}
    temp = FILE.with_suffix(".tmp")
    temp.write_text(json.dumps(content, ensure_ascii=False, indent=2), encoding="utf8")
    temp.replace(FILE)


def direct(task):
    url = browser.destination(task)
    if not url:
        return None
    for name, home in PAGES.items():
        if home == url:
            return Step(name)
    parsed = urlsplit(url)
    for name, (base, key) in SEARCH.items():
        if url.startswith(base + "?"):
            query = parse_qs(parsed.query)[key][0]
            if re.search(r"然后|之后|同时|并且|再打开|再启动|接着", query):
                return None
            return Step(name, query)
    return None


def infer(task):
    llama.ensure_server()
    response = llama.request("/v1/chat/completions", {
        "model":llama.ALIAS, "temperature":0, "max_tokens":240,
        "messages":[{"role":"system","content":PROMPT},{"role":"user","content":task}],
        "chat_template_kwargs":{"enable_thinking":False},
        "response_format":{"type":"json_schema","json_schema":{"name":"local_plan","strict":True,"schema":SCHEMA}}
    }, timeout=60)
    try:
        choice = response["choices"][0]
        if choice["finish_reason"] != "stop":
            raise LocalError("模型输出不完整，未执行。")
        data = json.loads(choice["message"]["content"])
        return validate(data["steps"], task)
    except (KeyError, IndexError, TypeError, ValueError) as exc:
        raise LocalError("本地模型未给出有效步骤。") from exc


def plan(task):
    task = task.strip()
    if not task or len(task)>400 or SENSITIVE.search(task):
        raise LocalError("请使用不含敏感信息的简短指令。")
    wait = re.fullmatch(r"(?:等|等待)\s*Codex\s*(?:回到|恢复)?空闲(?:[，, ]*(?:以后|之后|后|然后|再)[，, ]*(?:再)?(.+?))?[。！？]?", task, re.I)
    if wait:
        follow = wait[1]
        steps = ()
        if follow:
            follow = follow.strip()
            if re.fullmatch(r"(?:运行|执行|使用)指南[ ：:]*[\w -]{1,24}", follow):
                steps = plan(follow)[1]
            else:
                app = re.fullmatch(r"(?:打开|启动)\s*(记事本|计算器)", follow)
                step = Step(app[1]) if app else direct(follow)
                if not step or step.query:
                    raise LocalError("等待后请指定已有指南、应用或网站首页。")
                steps = (step,)
        return "界面等待", validate([vars(s) for s in (Step(WAIT), *steps)])
    if re.search(r"(?:等|待|完成|结束).*codex|codex.*(?:空闲|完成|结束)",task,re.I):
        raise LocalError("请用「等待 Codex 空闲后运行指南 名称」。空闲无法证明任务成功。")
    match = re.fullmatch(r"(?:运行|使用|执行|按)?指南[ ：:]*([^。！？]+)[。！？]?", task)
    if match:
        name = match[1].strip()
        steps = read_guides().get(name)
        if not steps:
            raise LocalError("未找到该指南，点击「我的指南」选择已有名称。")
        return "指南 · " + name, steps
    if RISK.search(task) or re.search(r"别打开|不要|禁止|无需|不用打开", task):
        raise LocalError("本地模式不支持这个操作，未执行。")
    if notepad_story.recognize(task):
        return "本机 Qwen 4B · 小故事", (notepad_story.compose(),)
    if "记事本" in task and "故事" in task and not task.startswith("匹配指南"):
        raise LocalError("写故事请单独使用「"+notepad_story.TASK+"」")
    if task.startswith("匹配指南"):
        query = task[4:].strip(" ：:。！？")
        saved, index = catalog()
        candidates = index.search(query)
        name = query if query in saved else guide_index.select(query, candidates)
        # Keep immutable steps from the same catalog even if a guide is
        # re-published while Qwen is selecting, or between preview and run.
        steps = saved[name]
        return f"指南 · {name} · {revision(steps)}", steps
    clauses = browser.split_search(task)
    if clauses:
        first, second = clauses
        search = direct(first)
        app = re.fullmatch(r"(?:打开|启动)\s*(?:一下\s*)?(.+)", second)
        target = Step(app[1]) if app and app[1] in APPS else direct(second)
        if not search or not search.query or not target or target.query:
            raise LocalError("无法完整识别搜索后的操作，未执行。请分步操作。")
        # The pill requires confirmation for every multi-step plan.
        return "本机快捷", (search, target)
    step = direct(task)
    if step:
        return "本机快捷", (step,)
    return "Qwen 4B", infer(task)


def format_steps(steps):
    return "\n".join(f"{i}. {s.label()}" for i,s in enumerate(steps,1))
