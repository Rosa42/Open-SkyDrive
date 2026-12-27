"""Read one public research command from stdin. Defaults to offline preview."""

import argparse
import json
import sys
import threading
import time

from local_llama import LocalError
from research import recognize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--execute", action="store_true", help="Open Baidu and use GitHub and OpenCode Go.")
    args = parser.parse_args()
    start = time.monotonic()

    def report(stage, **metadata):
        print(json.dumps(dict(stage=stage, ms=round((time.monotonic() - start) * 1000), **metadata)), flush=True)

    try:
        request = recognize(sys.stdin.read().strip())
        if not request:
            raise LocalError("请输入百度开源项目调研和 Excel 导出请求。")
        if not args.execute:
            print(request.preview())
            return 0
        from research.runner import run

        path, matched, count = run(request, threading.Event(), report)
        report("done", matched=matched, rows=count)
        print(path)
        return 0
    except LocalError as exc:
        print(str(exc), file=sys.stderr)
        return 1


if __name__ == "__main__":
    raise SystemExit(main())
