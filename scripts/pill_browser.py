"""Direct browser navigation for explicit requests. No shell or input injection."""
import os
import re
import time
from pathlib import Path
from urllib.parse import urlencode

LEASE = Path(__file__).resolve().parents[1] / ".scratch" / "browser-until"
SITES = {
    "百度": "https://www.baidu.com/",
    "浏览器": "https://www.baidu.com/",
    "谷歌": "https://www.google.com/",
    "google": "https://www.google.com/",
    "必应": "https://www.bing.com/",
    "bing": "https://www.bing.com/",
    "github": "https://github.com/",
    "知乎": "https://www.zhihu.com/",
    "哔哩哔哩": "https://www.bilibili.com/",
}
ENGINES = {
    "百度": ("https://www.baidu.com/s", "wd"),
    "谷歌": ("https://www.google.com/search", "q"),
    "必应": ("https://www.bing.com/search", "q"),
}


def enable(on):
    LEASE.parent.mkdir(exist_ok=True)
    LEASE.write_text(str(int(time.time()) + 3600 if on else 0), encoding="ascii")


def remaining():
    try:
        seconds = int(LEASE.read_text(encoding="ascii")) - time.time()
        return int(seconds) if 0 < seconds <= 3600 else 0
    except (OSError, ValueError):
        return 0


_BROWSER = re.compile(r"^(?:打开|启动)\s*(?:一下\s*)?(?:默认\s*)?浏览器")
_SEPARATOR = re.compile(r"^[\s，,。；;]*(?:(?:然后|并且|并|再)[\s，,。；;]*)?")
_SEARCH = re.compile(r"(?:(?:用|在)?(百度|谷歌|必应)(?:上)?)?(?:搜索一下|搜索|搜一下|搜|查一下)[\s:：]*(.+)")
# Match an action after a clause boundary, not just a word such as 再见 or 并发.
_FOLLOWUP = re.compile(
    r"(?:[，,。；;]|然后|接着|之后|随后|同时|并且|并|再)[\s，,。；;]*"
    r"(?:(?:然后|接着|之后|随后|同时|并且|并|再)[\s，,。；;]*)?"
    r"(?=(?:请你?|帮我|给我|替我)?\s*(?:打开|启动|访问|进入|点击|输入|填写|搜索|搜一下|查一下))"
)


def _request(text):
    return re.sub(r"^(?:麻烦你|请你|请)?\s*(?:帮我|给我|替我)?\s*", "", text)


def _target(task):
    text = _request(task.strip().rstrip("。！!").strip())
    # Strip the browser clause first. Otherwise the site regex consumes a
    # whole unpunctuated sentence as an unknown site, skipping search.
    browser = _BROWSER.match(text)
    if browser:
        rest = text[browser.end():]
        if not rest:
            return "打开浏览器"
        text = _request(_SEPARATOR.sub("", rest, count=1))
    return text


def has_followup(query):
    return bool(_FOLLOWUP.search(query)) or wants_report(query)


def wants_report(task):
    return bool(re.search(r"excel|xlsx", task, re.I)
                and re.search(r"调研|汇总|整理|导出|生成|写入|保存为|做成|制作|表单给我", task))


def split_search(task):
    """Return separate search and follow-up clauses without dispatching either."""
    text = _target(task)
    match = _SEARCH.fullmatch(text)
    if match:
        boundary = _FOLLOWUP.search(text, match.start(2))
        if boundary:
            return text[:boundary.start()].rstrip(), _request(text[boundary.end():].lstrip())
    return None


def destination(task):
    text = _target(task)
    site = re.fullmatch(r"(?:打开|访问|进入|启动)\s*(?:一下\s*)?(?:默认)?([A-Za-z一-龥]+?)(?:首页|官网|网站)?", text)
    if site:
        return SITES.get(site[1].lower())
    match = _SEARCH.fullmatch(text)
    if not match:
        return None
    query = match[2].strip()
    if has_followup(query):
        return None
    if not query or len(query) > 200 or re.search(r"[\x00-\x1f]|密码|验证码|密钥|令牌|api.?key|token|sk-", query, re.I):
        return None
    base, key = ENGINES[match[1] or "百度"]
    return base + "?" + urlencode({key: query})


def needs_browser(task):
    """Identify an explicit browser launch, even if its follow-up is unknown."""
    return bool(_BROWSER.match(_request(task.strip())))


def navigate(url, live):
    if not live:
        print("[local] cmd 1.1 打开 " + url)
        print("result: 仅预览，未打开浏览器")
        return 0
    try:
        os.startfile(url)
    except OSError as exc:
        print("result: 无法启动默认浏览器，请检查 Windows 默认浏览器设置。", exc.winerror)
        return 1
    print("result: 已交给默认浏览器打开，请查看浏览器标签页。")
    return 0
