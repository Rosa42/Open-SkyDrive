"""Single local writing intent. The model produces prose and never chooses an application."""

from dataclasses import dataclass, field
import multiprocessing
import os
from pathlib import Path
import re
import subprocess
import time

import local_llama as llama
from local_llama import LocalError
from screen_control.core import Journal, Refused, Request, Result, execute
from screen_control.worker import Worker

TASK = "打开一个记事本，然后帮我写一个小故事"
_INTENT = re.compile(
    r"(?:请)?(?:帮我|给我)?(?:先)?(?:打开|启动|新建)(?:一个|个|一下)?(?:新的?)?(?:Windows)?记事本"
    r"[，,。；;]?(?:然后|接着|并且|并|再)?(?:请)?(?:帮我|给我|为我)?(?:在里面|在其中)?"
    r"(?:写|写下|创作|编)(?:一个|一篇|一则|个|篇|则)?(?:中文)?(?:小|短|简短的)?故事[。！!？?]?",
    re.I,
)


@dataclass(frozen=True)
class Draft:
    text: str = field(repr=False)

    def __post_init__(self):
        if (
            not self.text.isprintable()
            or not 36 <= len(self.text) <= 256
            or len(self.text.encode("utf-16-le")) > 512
            or len(re.findall(r"[\u3400-\u9fff]", self.text)) < 24
            or not self.text.endswith(("。", "！", "？", "”", "」", "…"))
            or "://" in self.text
            or "\x60" in self.text
        ):
            raise LocalError("小故事格式或长度不合适，未打开记事本。请重新预览。")

    def preview(self):
        return (
            "将打开系统记事本，在新空白页写入以下小故事并读回核对。\n\n"
            + self.text
            + "\n\n仅在本机生成，不自动保存文件。"
        )


def recognize(task):
    return bool(_INTENT.fullmatch(task.replace(" ", "").replace("　", "")))


def compose():
    llama.ensure_server()
    payload = {
        "model": llama.ALIAS,
        "temperature": 0.8,
        "max_tokens": 410,
        "chat_template_kwargs": {"enable_thinking": False},
        "messages": [
            {
                "role": "user",
                "content": "请创作一个有具体细节、意外转折且结尾温暖的原创中文小故事。选一个日常事物做主角。"
                "写成一段约120个汉字的完整故事，最多180个字。直接输出正文，不要标题、前言、解释、代码或格式标记。",
            }
        ],
    }
    try:
        choice = llama.request("/v1/chat/completions", payload, timeout=65)["choices"][0]
        text = choice["message"]["content"]
        if choice["finish_reason"] == "stop" and isinstance(text, str):
            return Draft("".join(line.strip() for line in text.splitlines()))
    except (IndexError, KeyError, TypeError, ValueError):
        pass
    raise LocalError("本机模型未生成完整故事，未打开记事本。")


def editors():
    """Take handle inventory only, including hidden tabs. Do not read existing content."""
    import win32gui as gui

    found = set()

    def root(h, _):
        if gui.GetClassName(h).lower() == "notepad":

            def child(c, _):
                if gui.GetClassName(c).casefold() in ("edit", "richeditd2dpt"):
                    found.add((h, c))

            gui.EnumChildWindows(h, child, None)

    gui.EnumWindows(root, None)
    return found


def new_editor(before, now):
    fresh = now - before
    if len(fresh) > 1:
        raise Refused("新出现了多个编辑框，无法确认目标，未写入")
    return next(iter(fresh), None)


def verify_program(pid):
    import win32api
    import win32process

    handle = win32api.OpenProcess(0x410, False, pid)
    try:
        path = Path(win32process.GetModuleFileNameEx(handle, 0))
    finally:
        handle.Close()
    windows = Path(os.environ["SystemRoot"])
    store = Path(os.environ["ProgramFiles"]) / "WindowsApps"
    if path in (windows / "notepad.exe", windows / "System32/notepad.exe"):
        return
    if (
        path.parent.parent.parent == store
        and path.parent.name.lower() == "notepad"
        and path.name.lower() == "notepad.exe"
        and re.fullmatch(
            r"Microsoft\.WindowsNotepad_[\d.]+_(?:x64|arm64|x86)__8wekyb3d8bbwe", path.parent.parent.name, re.I
        )
    ):
        return
    raise Refused("未能验证系统记事本身份，未写入")


def guard_page(w, editor):
    import win32gui as gui
    from pill_focus import owner
    from screen_control.windows import check, receiver, native_text

    check(w)
    if (
        w.klass.casefold() != "notepad"
        or owner(editor) != w.pid
        or gui.GetAncestor(editor, 2) != w.hwnd
        or gui.GetClassName(editor).casefold() not in ("edit", "richeditd2dpt")
        or not gui.IsWindowVisible(editor)
        or not gui.IsWindowEnabled(editor)
        or receiver(w) != editor
        or gui.GetWindowLong(editor, -16) & 0x820
    ):
        raise Refused("新记事本页失去焦点或不可编辑，未写入")
    if gui.SendMessage(editor, 14, 0, 0) or native_text(editor):
        raise Refused("新页面已有内容，未写入")


def prepare(w, editor, body):
    import win32gui as gui
    from screen_control.windows import automation, pattern, native_text

    verify_program(w.pid)

    def guard():
        guard_page(w, editor)

    def verify():
        from screen_control.windows import check
        from pill_focus import owner

        check(w, active=False)
        return (
            owner(editor) == w.pid
            and gui.GetAncestor(editor, 2) == w.hwnd
            and gui.IsWindowVisible(editor)
            and native_text(editor) == body
        )

    guard()
    u, api, _ = automation(w)
    control = api.ElementFromHandle(editor)
    if (
        control.CurrentNativeWindowHandle != editor
        or control.CurrentProcessId != w.pid
        or control.CurrentIsPassword
        or control.CurrentIsOffscreen
        or not control.CurrentIsEnabled
    ):
        raise Refused("编辑器身份或可用状态不符")
    value = pattern(control, u, "Value")
    if value:
        if value.CurrentIsReadOnly or value.CurrentValue:
            raise Refused("记事本不是可写的空白页")
        return "P0", guard, lambda: value.SetValue(body), verify
    # Native edit command to one checked HWND. No global keys, file writes or clipboard.
    return "EM_REPLACESEL", guard, lambda: gui.SendMessage(editor, 0x00C2, 1, body), verify


def write(log, w, editor, body, stopped, *, action_id=None):
    req = Request(w, "type", text=body, **({"action_id": action_id} if action_id else {}))
    return execute(req, log, lambda: prepare(w, editor, body), stopped)


def _worker(channel, log_path, before, draft):
    import win32api
    import win32gui as gui
    from pill_focus import owner
    from screen_control.windows import bind, ensure_dpi_aware

    def stopped():
        return (
            channel.poll()
            or bool(win32api.GetAsyncKeyState(27) & 0x8000)
            or not multiprocessing.parent_process().is_alive()
        )

    try:
        ensure_dpi_aware()
        deadline = time.monotonic() + 9
        candidate = None
        while time.monotonic() < deadline:
            if stopped():
                raise Refused("已停止，未写入")
            item = new_editor(before, editors())
            if candidate and candidate != item:
                raise Refused("新建的编辑器已变化，未写入")
            if item:
                top, editor = candidate = item
                if gui.IsWindowVisible(editor) and gui.GetForegroundWindow() == top:
                    w = bind(top, owner(top))
                    time.sleep(0.25)
                    if new_editor(before, editors()) != candidate:
                        raise Refused("新建页已变化，未写入")
                    if draft is None:
                        verify_program(w.pid)
                        guard_page(w, editor)
                        result = (w, editor)
                    else:
                        result = write(Journal(log_path), w, editor, draft.text, stopped)
                    break
            time.sleep(0.08)
        else:
            raise Refused("未找到本次新开的前台记事本空白页，请检查窗口")
    except Refused as exc:
        result = Result("blocked", "local", str(exc))
    except Exception as exc:
        result = Result("unknown", "local", "请检查记事本，未重试 · " + type(exc).__name__)
    channel.send(result)
    channel.close()


def launch(draft, stop):
    if not isinstance(draft, Draft):
        raise LocalError("缺少已预览的故事")
    return open_page(stop, draft)


def open_page(stop, draft=None):
    from screen_control.foreground import foreground
    with foreground(worker=draft is None):
        return _open_page(stop,draft)


def _open_page(stop, draft=None):
    before = editors()
    path = Path(os.environ["SystemRoot"]) / "System32/notepad.exe"
    if stop.is_set():
        return Result("blocked", "local", "已停止")
    subprocess.Popen([str(path)], cwd=path.parent, shell=False)
    job = Worker(_worker, llama.DATA / "screen.sqlite3", before, draft)
    try:
        return job.call(timeout=14, stop=stop)
    except Exception:
        return Result("unknown", "local", "记事本响应超时或中断，请核对，未重试")
