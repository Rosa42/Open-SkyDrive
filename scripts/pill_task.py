"""One Freefall CLI session. Read task via stdin, never from command line."""
import os
import sys
import asyncio
import ctypes
import pill_browser
import pill_trace as trace
from opencode_go import MODEL, URL, run_log_dir
from pill_focus import api, owner, external, guarded_backend, TITLE, STOP
from freefall.act import backend
from freefall import safety
from freefall.safety.gate import confirm_prompt
from freefall.cli import main


pill_pid = int(os.environ.get("FREEFALL_PILL_PID", "0")) or owner(api.FindWindowW(None, TITLE))


async def confirm(cmd, verdict):
    trace.log("approval.request", verb=getattr(cmd, "verb", "unknown"), focus=trace.describe(trace.focus()))
    prompt = confirm_prompt(cmd, verdict)
    target = api.GetForegroundWindow()
    if not external(target, pill_pid) or TITLE in prompt:
        trace.log("approval.blocked")
        print(STOP, flush=True)
        return False
    accepted = await asyncio.to_thread(
        ctypes.windll.user32.MessageBoxW, 0, prompt, "Freefall · 确认操作", 0x40134
    ) == 6
    trace.log("approval.answer", accepted=accepted, focus=trace.describe(trace.focus()))
    if not accepted:
        return False
    for _ in range(10):
        if api.GetForegroundWindow() == target and external(target, pill_pid):
            return True
        await asyncio.sleep(0.05)
    print(STOP, flush=True)
    return False


def run():
    task = sys.stdin.read().strip()
    url = pill_browser.destination(task)
    initial = trace.describe(trace.focus())
    trace.log("task.start", pid=os.getpid(), pill=pill_pid, chars=len(task),
              route="browser" if url else "model", mode="quick" if sys.argv[1:] == ["quick"]
              else "live" if sys.argv[1:] == ["live"] else "preview",
              expected=int(os.environ.get("FREEFALL_PILL_TARGET", "0")),
              focus=initial)
    if sys.argv[1:] == ["quick"] and (not url or not pill_browser.remaining()):
        trace.log("quick.blocked", reason="unmatched" if not url else "expired")
        raise SystemExit("快捷模式已到期或指令不匹配，请重新执行。")
    # Rejecting an ambiguous shortcut should not silently start screen capture.
    if not url and pill_browser.split_search(task):
        trace.log("browser.compound")
        raise SystemExit("搜索后还有其他操作，请切换至本机模式或分步操作。")
    if url:
        live = sys.argv[1:] in (["live"], ["quick"])
        result = pill_browser.navigate(url, live)
        trace.log("browser.dispatch", action="search" if "?" in url else "open",
                  outcome="preview" if not live else "failed" if result else "handed_off")
        raise SystemExit(result)
    if (sys.argv[1:] == ["live"] and pill_browser.needs_browser(task)
            and initial.get("app") in {"chatgpt.exe", "codex.exe"}):
        trace.log("target.blocked", reason="browser_request_in_chat")
        raise SystemExit("未匹配浏览器快捷指令，已避免向聊天窗口输入。请用「打开百度」或「搜索 关键词」。")
    safety.terminal_confirm = confirm
    os.environ["DEEPSEEK_API_KEY"] = os.environ["OPENCODE_API_KEY"].strip()
    os.environ["FREEFALL_DEEPSEEK_BASE_URL"] = URL
    flags = ["--dry-run", "--max-turns", "1", "--no-tap"]
    if sys.argv[1:] == ["live"]:
        expected = int(os.environ.get("FREEFALL_PILL_TARGET", "0"))
        trace.init_controls()
        trace.log("target.check", focus=trace.describe(trace.focus()))
        current = api.GetForegroundWindow()
        if not external(current, pill_pid) or (expected and current != expected):
            trace.log("target.blocked")
            raise SystemExit(STOP)
        backend.live_backend = lambda: guarded_backend(pill_pid)
        flags = ["--live", "--yes-live", "--max-turns", "6"]
    raise SystemExit(main(["run", "--runs-dir", run_log_dir(), "--provider", "deepseek:" + MODEL, "--text", task, *flags]))


if __name__ == "__main__":
    trace.start()
    try:
        run()
    except SystemExit as exc:
        trace.log("task.end", code=exc.code if isinstance(exc.code, int) else 1)
        raise
    except Exception as exc:
        trace.log("task.error", error=type(exc).__name__, winerror=getattr(exc, "winerror", None))
        raise
