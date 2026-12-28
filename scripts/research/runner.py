"""A bounded read-only research workflow, shared by the pill and the CLI."""

import asyncio
import sys

import httpx
from local_guides import Step
from local_llama import BASE, LocalError
from . import baidu, excel, sources
from .cloud import Cloud


async def collect(request, cloud, stopped, report):
    def checkpoint(stage=None, **meta):
        if stage and not stopped.is_set():
            report(stage, **meta)
        if stopped.is_set():
            raise LocalError("已停止。")

    step = Step("百度搜索", request.query)
    checkpoint("search")
    step.launch()
    checkpoint()
    async with httpx.AsyncClient(
        timeout=9, limits=httpx.Limits(max_connections=5), headers={"User-Agent": "Open-SkyDrive/0.3 research"}
    ) as client:

        async def observe():
            try:
                async with asyncio.timeout(10):
                    return await asyncio.to_thread(baidu.read, request, stopped)
            except Exception as e:
                report("unavailable", reason=type(e).__name__)
                return False, []

        term, primary, (matched, hints) = await asyncio.gather(
            cloud.plan(request), sources.metadata(client, request.project), observe()
        )
        checkpoint("verify", matched=matched, hints=len(hints))
        docs = await sources.evidence(client, request, primary, term, hints)
    checkpoint()
    if not docs:
        raise LocalError("未获取到可核验的 GitHub 文档，请检查网络、公开仓库名或接口限额。")
    checkpoint("summarize", documents=len(docs))
    rows = await cloud.summarize(request, docs)
    checkpoint("export", rows=len(rows))
    status = (
        f"已读取百度结果页，提取到 {len(hints)} 个相关仓库线索，另查 GitHub 公开文档。"
        if matched
        else "已请求打开百度，未确认读到结果页。清单依据 GitHub 公开文档生成。"
    )
    content = excel.render(request, docs, rows, step.url(), status, term)
    checkpoint()
    return excel.publish(content, stopped), matched, len(rows)


def run(request, stopped, report):
    if str(BASE / "src") not in sys.path:
        sys.path.insert(0, str(BASE / "src"))
    cloud = Cloud(report)

    async def drive():
        if stopped.is_set():
            raise LocalError("已停止。")
        async with asyncio.timeout(120):
            task = asyncio.create_task(collect(request, cloud, stopped, report))
            try:
                while not task.done() and not stopped.is_set():
                    await asyncio.wait([task], timeout=0.1)
                # Once the file was renamed its receipt wins a concurrent stop.
                # Reading the result also consumes any completed task exception.
                if task.done():
                    return task.result()
                raise LocalError("已停止。")
            finally:
                stopped.set()
                if not task.done():
                    task.cancel()
                    await asyncio.gather(task, return_exceptions=True)

    try:
        return asyncio.run(drive())
    except TimeoutError:
        raise LocalError("端云调研超时，未生成文件。") from None
    except OSError:
        raise LocalError("浏览器启动或本地文件操作失败，请检查系统设置。") from None
