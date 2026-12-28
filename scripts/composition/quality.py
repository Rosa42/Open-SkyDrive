"""Pre-preview content checks. Never certify semantics from a UI readback."""

import re
import unicodedata
from .planner import TERMS
from .engine import Refused

# These checks apply to the current operation only. Later operations named
# in the user's goal must not rewrite this node's contract.
FACTUAL = re.compile("公告|通知|告示|启事|邀请|提醒|预告|声明|通告")
SHORT = re.compile("标语|口号|宣传语")
NUMBER = re.compile(r"\d+(?:\.\d+)?")
HOURS = {
    name: str(i)
    for i, name in enumerate(
        "零 一 二 三 四 五 六 七 八 九 十 十一 十二 十三 十四 十五 十六 十七 十八 十九 二十 二十一 二十二 二十三 二十四".split()
    )
}
HOURS["两"] = "2"
HOUR = re.compile(r"([零一二三四五六七八九十两]+)点(?!半|[零一二三四五六七八九十两\d])")
DATE = re.compile(
    r"[一二三四五六七八九十零〇两Xx某]+[月日号时点]|(?:下下?|本|这|上)?(?:星期|周|礼拜)[一二三四五六日天末]|下下?(?:周|星期|礼拜)"
    r"|下个?月|次日|明天|后天"
)
SEGMENT = re.compile(
    r"然后|接着|随后|再(?=将|把|译|翻|提|抽|改|写|概|总|压|润|校|缩|列|归|转|浓)"
    r"|并且?(?=" + "|".join(TERMS.values()) + r"|浓缩)"
)


def writing_request(spec):
    """Keep the planner's delivery clauses out of the content generator."""
    _, separator, goal = spec.partition("完整要求为")
    if not separator:
        return spec
    goal = goal.removeprefix("「").removesuffix("」")
    routing = re.compile(
        r"^(?:请|再|和|并且|并|同时|另|另外|然后|先|最后|仅|只|别|不|不用|不要|\s)*"
        r"(?:预览|看成稿|存盘|保存|写文件|导出|(?:新?建|放|写入|打开|填入|输出|存|创建|生成).*(?:TXT|记事本|Notepad))",
        re.I,
    )
    sections = []
    for block in SEGMENT.split(goal):
        parts = [p.strip() for p in re.split(r"[,，;；。]", block)]
        content = "，".join(p for p in parts if p and not routing.search(p))
        if content:
            sections.append(content)
    if not sections:
        raise Refused("未找到正文处理要求，请将写作与交付分句说明")
    if len(sections) == 1 or "原创" in spec.partition("完整要求为")[0]:
        return sections[0]
    prefix = spec.partition("完整要求为")[0]
    verbs = next((pattern for pattern in TERMS.values() if re.search(pattern, prefix)), None)
    matches = [part for part in sections if verbs and re.search(verbs, part)]
    if len(matches) != 1:
        raise Refused("无法区分前后处理要求，请将各步分开说明")
    return matches[0]


def operation(spec):
    prefix, _, goal = spec.partition("完整要求为")
    if "总结" in prefix:
        return "summary"
    if "提取" in prefix:
        return "extract"
    if "翻译" in prefix:
        return "translate"
    content = writing_request(spec) if goal else spec
    if SHORT.search(content):
        return "short"
    if FACTUAL.search(content):
        return "notice"
    return "general"


def guidance(spec):
    return {
        "summary": "只保留原文核心事件和关键事实，用简短通顺的一句话概括，不能整段照抄。时间和数字如保留必须使用原说法，不得改变含义。",
        "extract": "只返回用户点名的字段值，不得带入原文其他内容、背景、附加提醒、问候和说明。多个字段用逗号分隔。不要提前翻译。",
        "translate": "将本步骤输入的正文翻译为指定语言，只输出译文，不附原文。不增减事实，保留阿拉伯数字及专名，禁止根据整体任务扩写。",
        "short": "一句简短有力的口号，最多24个字。不要加解释、标题、表情和落款。",
        "notice": (
            "只用一句话复述提供的确定安排。禁止自行添加日期、占位符、原因、后续恢复安排、例外、联系方式或落款。缺失信息直接略去。"
            "严格模仿例子，越短越好。例：拟一则公告，泳池周一停用 → 泳池周一停用，敬请谅解。"
            "写一句邀请游览苏州的文案 → 诚邀您来苏州，感受水乡之美！"
        ),
        "general": "只完成当前处理，要求包含的词语原样保留，不要补写无关的解释。",
    }[operation(spec)]


def retry_hint(spec, source):
    if source and operation(spec) in ("notice", "general"):
        dates = list(dict.fromkeys(DATE.findall(source)))
        if dates:
            return "时间词必须逐字原样保留为「" + "、".join(dates) + "」，禁止增加任何前后缀。"
    return ""


def issue(spec, source, text):
    kind = operation(spec)
    if kind == "short" and (len(text) > 24 or re.search(r"[。！？!?].", text)):
        return "只返回一句不超过24字的简短口号。"
    if source and kind in ("summary", "extract"):

        def compact(value):
            return re.sub(r"[\W_]+", "", value)

        size = len(compact(source))
        if size >= 10 and len(compact(text)) >= size:
            return f"结果没有精简。仅保留要求的要点，压缩到{size * 7 // 10}字以内。"
    if kind == "notice" or source:
        evidence = unicodedata.normalize("NFKC", source or writing_request(spec))
        result = unicodedata.normalize("NFKC", text)
        given = set(NUMBER.findall(evidence))
        actual = set(NUMBER.findall(result))
        if kind == "translate":
            hours = {HOURS[h] for h in HOUR.findall(evidence) if h in HOURS}
            if hours:
                normalized = re.sub(
                    r"(?<!\d)(\d{1,2}):00(?!\d)",
                    lambda m: m[1] if m[1] in hours else m[0],
                    result,
                )
                actual = set(NUMBER.findall(normalized))
            if not given <= actual or actual - given - hours:
                return "数字遗漏或被改写，请保留原文的阿拉伯数字。"
        if kind == "translate" and re.search("英文|英语", writing_request(spec)) and re.search("[一-鿿]", text):
            return "只返回英文译文。"
        if kind != "translate" and (actual - given or set(DATE.findall(result)) - set(DATE.findall(evidence))):
            return "出现未经提供的具体数字或日期，删除虚构信息并保持原有时间表述。"
        if kind in ("notice", "general") and set(DATE.findall(evidence)) - set(DATE.findall(result)):
            return "完整保留输入中的时间表述。"
    if not text.strip() or not text.isprintable() or len(text.encode("utf-16-le")) > 512:
        return "请改写为一段不超过180字的纯文本。"
    return ""
