"""Qwen selects capability IDs. Scope, wiring, grants and evidence remain local."""

from dataclasses import dataclass, field
import json
import re
import unicodedata

import guide_index
import local_llama as llama
from local_guides import RISK, SENSITIVE
from .engine import Graph, Node, Refused, Scope


@dataclass(frozen=True)
class Option:
    id: int
    name: str
    op: str


OPTIONS = (
    Option(1, "原创撰写文章、诗歌、故事、通知等新内容", "text.generate"),
    Option(2, "改写、转述、变换风格", "text.transform"),
    Option(3, "翻译成指定语言", "text.transform"),
    Option(4, "总结、概括、缩写为摘要", "text.transform"),
    Option(5, "提取信息、列出关键点", "text.transform"),
    Option(6, "润色、校对、修正文句", "text.transform"),
    Option(8, "将最终正文写入新记事本", "editor.insert"),
    Option(9, "新建独立 TXT 文件写入同一正文", "file.create_text"),
)
BY_ID = {o.id: o for o in OPTIONS}
SINKS = {8: "editor", 9: "file"}
TERMS = {
    2: r"改写|转述|重写|换成|改成|写成|改编",
    3: r"翻译|译成|译为|翻成|英译|中译",
    4: r"总结|摘要|概括|提炼|压缩|缩写|归纳",
    5: r"提取|抽取|列出|摘出",
    6: r"润色|校对|修正|纠错",
}


@dataclass(frozen=True)
class Intent:
    goal: str = field(repr=False)
    provided: str = field(repr=False)
    scope: Scope
    required: tuple[int, ...]


def recall(query, options, *, allowed):
    eligible = {opt.name: opt for opt in options if opt.op in allowed}
    if len(eligible) <= 20:
        return tuple(eligible.values())
    index = guide_index.Index(eligible)
    hits = []
    for part in [query, *re.split(r"[，。；、 ]|然后|并且", query)]:
        for name in index.search(part, limit=10):
            if name not in hits:
                hits.append(name)
    return tuple(eligible[s] for s in hits[:20])


def parse(text):
    parts = re.split(r"(?:原文|素材)\s*[:：]", text, maxsplit=1)
    goal = unicodedata.normalize("NFKC", parts[0].strip())
    provided = parts[1].strip() if len(parts) > 1 else ""
    if (
        not goal
        or len(goal) > 400
        or SENSITIVE.search(goal)
        or RISK.search(goal)
        or len(provided) > 800
        or (len(parts) > 1 and not provided)
    ):
        raise Refused("请提供简短非敏感要求，原文最多 800 字符")
    if re.search(
        r"上传|下载|发送|邮件|分享|发布|转发|覆盖|另存为|网页|搜索|联网|脚本|运行|执行|打印|粘贴|剪贴板|云端|已有|原文件|追加|定时|浏览器|点击|快捷键|复制到|同步到|修改文件|读取文件|[\\/]|[a-z]:|\.txt\b|Excel|Word|PDF"
        r"|(?:打开|启动)(?!\s*(?:一个|个|一下)?(?:新的?)?\s*(?:记事本|notepad))",
        goal,
        re.I,
    ):
        raise Refused("当前仅支持本机短文、全新记事本与独立 TXT，文件名由你在执行时选择")
    selected = bool(re.search(r"选中|选取|选定|选区|划选|高亮", goal))
    if selected and provided:
        raise Refused("请只选用一种来源")
    source = "input" if provided else "selection" if selected else "original"
    # Negative constraints remove authority even if the model requests those sinks.
    no_save = r"(?:请)?(?:不需要|不要|不必|不准|不得|禁止|无需|不用|别|不)(?:另行|另|再|自动)?(?:保存|存盘|存储|存档|存文件|写文件|创建文件|导出)(?:为)?(?:\s*TXT)?"
    deny_save = bool(re.search(no_save, goal, re.I))
    positive = re.sub(no_save, "", goal, flags=re.I)
    if re.search(
        r"不要|禁止|不得|不准|不用|无需|别(?:写|存|开|动|碰|创建)|不(?:写入|打开|创建|需要|生成|放|存)", positive
    ):
        raise Refused("请明确保留的动作及目标，当前不支持这组否定要求")
    editor = bool(re.search(r"记事本|notepad", positive, re.I))
    file = bool(re.search(r"(?<![a-z])txt(?![a-z])", positive, re.I))
    if (
        (file and deny_save)
        or (
            editor
            and not re.search(
                r"打开|放|写入|填入|输入|交给|新建|启动|送到|用记事本|到\s*(?:新)?记事本|记事本[中里]", positive
            )
        )
        or (re.search(r"保存|存盘|导出|文件|另存", positive) and not file)
        or (file and not re.search(r"存|导出|生成|创建|写|建|输出|副本", positive))
        or ((editor or file) and re.search(r"仅预览|只(?:要|需)?预览|只看", positive))
    ):
        raise Refused("交付要求冲突或不明确，请只指定预览、新记事本或新 TXT")
    requested = frozenset(k for k, wanted in (("editor", editor), ("file", file)) if wanted)
    # A stated processing clause gives the decoder one slot. With no explicit
    # verb, leave the semantic choice open instead of guessing it in Python.
    required = []
    for clause in re.split(r"然后|接着|随后|再将|再把|再(?=\S)", positive):
        marks = sorted((m.start(), key) for key, pattern in TERMS.items() for m in re.finditer(pattern, clause))
        slots = []
        for _, key in marks:
            if not slots or slots[-1] != key:
                slots.append(key)
        if not slots and re.search(
            r"整理|加工|简化|重组|改为|转成|变成|浓缩|提要|优化|处理成|换一种|换个|用.+表达", clause
        ):
            slots.append(0)
        required.extend(slots)
    if source == "original":
        if not re.search(
            r"创作|起草|拟写|撰写|编写|编一|写一|写个|生成|写首|写篇|写封|写段|写则|写关于|写出|设计|作文|作诗|拟一|编个|写.{0,8}(?:诗|短文|故事|标语|通知|公告|文案)",
            goal,
        ) or re.search(r"这段|以下|下列|下面|上述|当前|上面|这篇|刚才|刚刚|此文", goal):
            raise Refused("请描述要创作的内容，或用「原文：」附上材料")
    elif not required:
        raise Refused("请说明希望如何处理原文")
    if len(required) + int(source == "original") > 5:
        raise Refused("一次最多五个文本处理步骤，请分段操作")
    return Intent(goal, provided, Scope(source, requested), tuple(required))


def candidates(request):
    allowed = {"text.transform", "editor.insert", "file.create_text"}
    if request.scope.source == "original":
        allowed.add("text.generate")
    return recall(request.goal, OPTIONS, allowed=allowed)


def propose(request):
    choices = candidates(request)
    step_ids = [c.id for c in choices if c.op.startswith("text.")]
    output_ids = [c.id for c in choices if c.id in SINKS]

    def ids(values, count):
        return {"type": "array", "items": {"type": "integer", "enum": values}, "minItems": count, "maxItems": count}

    schema = {
        "type": "object",
        "properties": {
            "source": {"type": "string", "enum": ["original", "input", "selection"]},
            "steps": ids(step_ids, len(request.required) + int(request.scope.source == "original")),
            "outputs": ids(output_ids, len(request.scope.outputs)),
        },
        "required": ["source", "steps", "outputs"],
        "additionalProperties": False,
    }
    prompt = (
        '从候选中选完成请求的最短操作序列。不要解释。严格以JSON输出 {"source":"来源","steps":[处理动作编号],"outputs":[交付动作编号]}。'
        "只列用户明确要求的动作编号。仅预览时 outputs 为空数组。每种处理只选必要的一项，禁止把其他可用工具也加进去。"
    )
    output = ",".join(f"{c.id}={c.name}" for c in choices if c.id in SINKS)
    steps = ",".join(f"{c.id}={c.name}" for c in choices if c.id not in SINKS)
    ask = f"处理动作可选 {steps}\n交付动作可选 {output}\n输入来源source={request.scope.source}\n用户要求：{request.goal}\n只选所需的最少编号。"
    payload = {
        "model": llama.ALIAS,
        "temperature": 0,
        "max_tokens": 128,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {"role": "system", "content": prompt},
            {"role": "user", "content": ask},
        ],
        "response_format": {
            "type": "json_schema",
            "json_schema": {"name": "compose", "strict": True, "schema": schema},
        },
    }
    llama.ensure_server()
    try:
        choice = llama.request("/v1/chat/completions", payload, timeout=40)["choices"][0]
        if choice["finish_reason"] == "stop":
            return json.loads(choice["message"]["content"])
    except (KeyError, IndexError, ValueError, TypeError):
        pass
    raise Refused("本机模型没有返回完整计划")


def text_node(request, option_id, index, args):
    opt = BY_ID[option_id]
    spec = f"只完成当前步骤「{opt.name}」，不要提前执行后续步骤。完整要求为「{request.goal}」"
    return Node(f"text{index}", opt.op, args, spec)


def compile_graph(request, answer):
    scope = request.scope
    if type(answer) is not dict or set(answer) != {"source", "steps", "outputs"} or answer["source"] != scope.source:
        raise Refused("模型未能核对来源或返回了未授权参数")
    steps, outputs = answer["steps"], answer["outputs"]
    listed = {o.id for o in candidates(request)}
    if (
        type(steps) is not list
        or type(outputs) is not list
        or not 1 <= len(steps) <= 5
        or any(type(i) is not int or i not in listed for i in steps + outputs)
        or any(i not in SINKS for i in outputs)
        or len(set(outputs)) != len(outputs)
        or {SINKS[i] for i in outputs} != scope.outputs
        or any(i in SINKS for i in steps)
    ):
        raise Refused("计划遗漏目标或超出要求，请检查处理方式和交付目标")
    original = scope.source == "original"
    transforms = steps[1:] if original else steps
    if (
        (original and steps[0] != 1)
        or 1 in transforms
        or len(transforms) != len(request.required)
        or any(expected and expected != actual for expected, actual in zip(request.required, transforms))
    ):
        raise Refused("模型选择的步骤未覆盖处理要求或顺序有误，请重新表述")
    # Resolve prerequisites from each requested result. Only the compiler
    # creates references, grants access to a source or activates a window.
    nodes = []

    def require_text(i):
        if i < 0:
            if scope.source == "selection":
                nodes.append(Node("selection", "text.read_selection"))
                return "selection"
            return "$input"
        opt = BY_ID[steps[i]]
        args = () if opt.op == "text.generate" else (require_text(i - 1),)
        node = text_node(request, opt.id, i, args)
        nodes.append(node)
        return node.id

    final = require_text(len(steps) - 1)
    if "editor" in scope.outputs:
        nodes.extend((Node("page", "editor.open_new"), Node("write", "editor.insert", ("page", final))))
    if "file" in scope.outputs:
        nodes.append(Node("file", "file.create_text", (final,)))
    graph = Graph(scope, tuple(nodes), final, tuple(steps), request.goal)
    graph.checked()
    return graph
