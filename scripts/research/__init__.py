"""Local routing only. Importing this package never loads a model or opens the network."""

from dataclasses import dataclass
import re

from local_llama import LocalError
from local_guides import RISK, SENSITIVE
from pill_browser import wants_report


@dataclass(frozen=True)
class Request:
    project: str
    topic: str

    @property
    def query(self):
        return f"{self.project} {self.topic}"

    def preview(self):
        return (
            f"百度搜索「{self.query}」\n"
            "并行请 DeepSeek 规划检索，读取百度结果中的相关仓库名。\n"
            "核对公开 GitHub 文档，让 DeepSeek 分类，本机生成 Excel。\n\n"
            "仅向 OpenCode Go 发送检索主题及公开项目资料，不发截图或本地文件。"
        )


# A narrow, explicit capability. Never send an unrecognized instruction to the cloud.
_SEARCH = re.compile(
    r"(?:请)?(?:帮我|给我|替我)?(?:用|在)?百度(?:上)?(?:一下|搜索一下|搜索|搜一下|搜|查一下)?"
    r"(?:有哪些|一下|关于)?([a-z0-9][a-z0-9_.-]{0,48}?)(?:的|有哪些)?"
    r"((?:开源)?(?:插件|扩展|技能|MCP|Skills?))"
    r"[，,。；;]?(?:并且|然后|并|再)?(?:帮我|给我)?"
    r"(?:调研|整理|汇总|做|输出|生成|导出|保存|制作|写入|到|成|为|一份|一个|个|份|成一张|一下|并|再|，|,)*"
    r"(?:Excel|xlsx)(?:表单|表格|文件|表)?(?:给我)?[。！!]?",
    re.I | re.ASCII,
)


def recognize(task: str) -> Request | None:
    """Keep ordinary requests on the existing local fast paths."""
    if not wants_report(task):
        return None
    if len(task) <= 240 and not SENSITIVE.search(task) and not RISK.search(task):
        match = _SEARCH.fullmatch(task.replace(" ", "").replace("　", ""))
        if match and ".." not in match[1] and not match[1].endswith("."):
            return Request(*match.groups())
    raise LocalError("暂仅支持公开项目调研，例如「百度搜索 VSCode 开源插件，汇总成 Excel」。未执行。")
