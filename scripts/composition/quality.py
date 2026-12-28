"""Pre-preview content checks. Never certify semantics from a UI readback."""

import re
import unicodedata

# These checks apply to the current operation only. Later operations named
# in the user's goal must not rewrite this node's contract.
FACTUAL = re.compile("公告|通知|告示|启事|邀请|提醒|预告|声明|通告")
SHORT = re.compile("标语|口号|宣传语")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
DATE = re.compile(r"(?:[一二三四五六七八九十零〇两]+[月日号时点]|(?:星期|周|礼拜)[一二三四五六日天])")


def writing_request(spec):
    """Keep the planner's delivery clauses out of the content generator."""
    _, separator, goal = spec.partition("完整要求为")
    if not separator:
        return spec
    parts = re.split(r"[,，;；。]", goal.removeprefix("「").removesuffix("」"))
    routing = re.compile(
        r"^(?:请|再|和|并且|并|同时|另|另外|然后|先|最后|仅|只|别|不|不用|不要|\s)*"
        r"(?:预览|看成稿|存盘|保存|写文件|导出|(?:新?建|放|写入|打开|填入|输出|存|创建).*(?:TXT|记事本|Notepad))",
        re.I,
    )
    content = [part.strip() for part in parts if part.strip() and not routing.search(part.strip())]
    return "，".join(content) or goal


def operation(spec):
    prefix, _, goal = spec.partition("完整要求为")
    if "总结" in prefix:
        return "summary"
    if "提取" in prefix:
        return "extract"
    if "翻译" in prefix:
        return "translate"
    if SHORT.search(goal or spec):
        return "short"
    if FACTUAL.search(goal or spec):
        return "notice"
    return "general"


def guidance(spec):
    return {
        "summary": "只保留原文核心事件和关键事实，用简短通顺的一句话概括，不能整段照抄。时间和数字如保留必须使用原说法，不得改变含义。",
        "extract": "只返回用户点名的字段值，不得带入原文其他内容、背景、附加提醒、问候和说明。多个字段用逗号分隔。不要提前翻译。",
        "translate": "将本步骤输入的正文翻译为指定语言，只输出译文，不附原文。不增减事实，保留阿拉伯数字及专名，禁止根据整体任务扩写。",
        "short": "一句简短有力的口号，最多24个字。不要加解释、标题、表情和落款。",
        "notice": "这是事实性文案。只写用户提供的确定信息，不能虚构具体日期、数字、原因、部门、安排、例外条款、联系方式或落款。缺失信息直接略去。保持简短。",
        "general": "只完成当前处理，不要补写无关的解释。",
    }[operation(spec)]


def issue(spec, source, text):
    kind = operation(spec)
    if kind == "short" and (len(text) > 24 or re.search(r"[。！？!?].", text)):
        return "只返回一句不超过24字的简短口号。"
    if source and kind in ("summary", "extract"):

        def compact(value):
            return re.sub(r"[\W_]+", "", value)

        size = len(compact(source))
        if size >= 10 and len(compact(text)) >= size:
            return "结果没有精简。重新压缩，去掉一切非必要信息，不得照抄整个输入。"
    if kind == "notice" or source:
        evidence = unicodedata.normalize("NFKC", source or spec)
        result = unicodedata.normalize("NFKC", text)
        given = set(NUMBER.findall(evidence))
        actual = set(NUMBER.findall(result))
        if kind == "translate" and not given <= actual:
            return "数字遗漏或被改写，请保留原文的阿拉伯数字。"
        if kind != "translate" and (actual - given or set(DATE.findall(result)) - set(DATE.findall(evidence))):
            return "出现未经提供的具体数字或日期，删除虚构信息并保持原有时间表述。"
    if not text.strip() or not text.isprintable() or len(text.encode("utf-16-le")) > 512:
        return "请改写为一段不超过180字的纯文本。"
    return ""
