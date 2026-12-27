"""Loopback-only measurements. Sends synthetic text, never launches generated actions."""

from __future__ import annotations
import argparse
import http.client
import json
from pathlib import Path
from time import perf_counter as now, sleep

import local_guides as g
import local_llama as ll

CASES = [
    "先打开计算器，再打开记事本",
    "我想算个账，调出计算器",
    "替我把 GitHub 和知乎都打开",
    "同时开一下记事本和百度",
    "使用必应找一找 Vulkan",
    "把知乎和记事本打开",
    "开一下记事本，顺便在百度搜今天的天气",
    "可以帮我把计算器打开吗",
    "帮我调出记事本",
    "打开百度和计算器",
]


def payload(text):
    return dict(
        model=ll.ALIAS,
        temperature=0,
        max_tokens=240,
        messages=[{"role": "system", "content": g.PROMPT}, {"role": "user", "content": text}],
        chat_template_kwargs={"enable_thinking": False},
        response_format={
            "type": "json_schema",
            "json_schema": {"name": "local_plan", "strict": True, "schema": g.SCHEMA},
        },
    )


def measure(group, i, body, prepare=False, output=None):
    t0 = now()
    if prepare:
        ll.ensure_server()
    data = json.dumps(dict(body, stream=True, stream_options={"include_usage": True}), ensure_ascii=False).encode()
    con = http.client.HTTPConnection(ll.HOST, ll.PORT, timeout=120)
    headers = {"Content-Type": "application/json", "Authorization": "Bearer " + ll.KEY.read_text().strip()}
    t1 = now()
    first = last = None
    chunks = []
    timing = {}
    usage = {}
    reason = ""
    try:
        con.request("POST", "/v1/chat/completions", data, headers)
        resp = con.getresponse()
        if resp.status != 200:
            raise RuntimeError((resp.status, resp.read(500)))
        for line in resp:
            if not line.startswith(b"data:"):
                continue
            raw = line[5:].strip()
            if raw == b"[DONE]":
                break
            part = json.loads(raw)
            timing = part.get("timings") or timing
            usage = part.get("usage") or usage
            for choice in part.get("choices", []):
                chunk = choice.get("delta", {}).get("content")
                if chunk:
                    last = now()
                    if first is None:
                        first = last
                    chunks.append(chunk)
                reason = choice.get("finish_reason") or reason
        end = now()
    finally:
        con.close()
    if first is None:
        raise RuntimeError("empty stream")
    n = usage.get("completion_tokens", timing.get("predicted_n", 0))
    content = "".join(chunks)
    row = {
        "group": group,
        "i": i,
        "setup_ms": round(1000 * (t1 - t0), 2),
        "ttft_ms": round(1000 * (first - t1), 2),
        "all_in_ttft_ms": round(1000 * (first - t0), 2),
        "total_ms": round(1000 * (end - t1), 2),
        "all_in_ms": round(1000 * (end - t0), 2),
        "output_tokens": n,
        "input_tokens": usage.get("prompt_tokens"),
        "processed": timing.get("prompt_n"),
        "cache": timing.get("cache_n"),
        "prefill_tps": timing.get("prompt_per_second"),
        "decode_tps": timing.get("predicted_per_second"),
        "stream_tps": round((n - 1) / (last - first), 2) if last > first and n > 1 else None,
        "stop": reason,
    }
    if isinstance(body["messages"][0]["content"], list):
        row["answer"] = content.strip()[:80]
    if "response_format" in body:
        try:
            steps = g.validate(json.loads(content)["steps"], body["messages"][-1]["content"])
            row["plan"] = [x.label() for x in steps]
        except Exception as exc:
            row["plan"] = type(exc).__name__
    print(json.dumps(row, ensure_ascii=False), flush=True)
    if output:
        with output.open("a", encoding="utf8") as f:
            f.write(json.dumps(row, ensure_ascii=False) + "\n")
    return row


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "case",
        choices=["first", "warm", "paced", "long", "uncached", "actual"],
        help="first measures current server state, paced waits 2 s, actual uses the non-streaming pill planner",
    )
    parser.add_argument("-n", type=int, default=10)
    parser.add_argument("--out", type=Path, help="Append measurements to a JSON Lines file")
    args = parser.parse_args()
    cases = CASES
    if args.n < 1:
        parser.error("-n must be positive")
    if args.case == "first":
        measure("first", 0, payload(cases[0]), True, args.out)
    elif args.case == "actual":
        for i in range(args.n):
            text = cases[i % len(cases)]
            t = now()
            try:
                source, steps = g.plan(text)
                labels = [x.label() for x in steps]
            except Exception as e:
                source = type(e).__name__
                labels = []
            row = dict(group="actual", i=i, source=source, total_ms=round(1000 * (now() - t), 2), plan=labels)
            print(json.dumps(row, ensure_ascii=False), flush=True)
            if args.out:
                with args.out.open("a", encoding="utf8") as f:
                    f.write(json.dumps(row, ensure_ascii=False) + "\n")
    else:
        ll.ensure_server()
        if args.case == "warm":
            measure("prime", 0, payload("请打开计算器"), False, args.out)
        for i in range(args.n):
            body = payload(cases[i % len(cases)])
            if args.case == "paced":
                sleep(2)
            elif args.case == "uncached":
                body["cache_prompt"] = False
            elif args.case == "long":
                rows = 24 if i % 2 == 0 else 72
                context = "\n".join(f"{j} | Edit | 普通文本输入区域 | 状态正常 | item {j + i}" for j in range(rows))
                body = dict(
                    model=ll.ALIAS,
                    temperature=0,
                    max_tokens=160,
                    cache_prompt=False,
                    chat_template_kwargs={"enable_thinking": False},
                    messages=[
                        {
                            "role": "user",
                            "content": f"第{i + 1}轮。根据下面模拟界面，逐行写出所有控件的编号、类型、说明、状态和可执行操作。详细写出每一个。\n"
                            + context,
                        }
                    ],
                )
            measure(args.case, i, body, args.case == "paced", args.out)
