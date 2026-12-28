"""Tk front end. Parsing and approvals run locally. Model and desktop workers never call Tk."""

from dataclasses import dataclass
from pathlib import Path
import threading
from tkinter import filedialog, messagebox

import local_llama
from .engine import Refused, Runtime, Preview, check_path, check_stop
from .local import Local
from .planner import BY_ID, parse, compile_graph, propose


@dataclass(frozen=True, repr=False)
class Reviewed:
    runtime: Runtime
    preview: Preview
    description: str


def build(request, window, stop):
    local_llama.prepare()
    answer = propose(request)
    check_stop(stop)
    graph = compile_graph(request, answer)
    runtime = Runtime(local_llama.DATA / "composition.db", Local(window))
    preview = runtime.preview(graph, stop, provided=request.provided)
    labels = [BY_ID[i].name for i in answer["steps"]]
    if window:
        labels.insert(0, "读取已确认的选区")
    elif request.provided:
        labels.insert(0, "使用所附原文")
    if "editor" in graph.scope.outputs:
        labels.append("写入新记事本并核验")
    if "file" in graph.scope.outputs:
        labels.append("独立新建 TXT 并核验")
    elif "editor" in graph.scope.outputs:
        labels.append("不自动保存")
    else:
        labels.append("仅预览")
    return Reviewed(runtime, preview, " → ".join(labels))


def submit(panel, task, live):
    app = panel.app
    if panel.record is not None:
        app.note.set("请先结束旧版指南录制。")
        return
    try:
        request = parse(task[3:].strip())
    except Refused as exc:
        app.note.set(str(exc))
        return
    panel.serial += 1
    serial = panel.serial
    stop = panel.composition_stop = threading.Event()
    app.busy = True
    app.layout(True)
    app.entry.configure(state="readonly")
    app.status.set("本机 4B · 组合规划")
    app.note.set("本机处理，审核前不会打开记事本或写文件。")
    panel.log("local.start", mode="compose", chars=len(task))
    if live and panel.preview and panel.preview[0] == task and isinstance(panel.preview[2], Reviewed):
        show(panel, serial, task, live, panel.preview[2])
        return
    panel.preview = None
    window = None
    if request.scope.source == "selection":
        import win32gui as gui
        from screen_control.windows import bind

        if not app.target:
            panel.finish("请在目标窗口选中文字后重试。")
            return
        try:
            window = bind(*app.target)
            title = gui.GetWindowText(window.hwnd)
        except Exception:
            panel.finish("目标窗口已变化，请重新选择。")
            return
        if not messagebox.askyesno(
            "确认读取选区",
            f"{title[:70]} · PID {window.pid}\n只读取这个窗口内的选中文字，在本机处理。继续吗？",
            parent=app.root,
            default="no",
        ):
            panel.finish("未读取，已取消")
            return
        if serial != panel.serial or stop.is_set():
            return

    def work():
        try:
            reviewed = build(request, window, stop)
            event = (serial, task, live, "composition", reviewed, None)
        except Refused as exc:
            event = (serial, task, live, "composition", None, str(exc))
        except Exception as exc:
            event = (serial, task, live, "composition", None, "本机组合失败，未交付 · " + type(exc).__name__)
        panel.events.put(event)

    threading.Thread(target=work, daemon=True).start()


def show(panel, serial, task, live, reviewed):
    app = panel.app
    stop = panel.composition_stop
    if serial != panel.serial or not stop or stop.is_set():
        return
    preview = reviewed.preview
    outputs = preview.graph.scope.outputs
    description = f"{reviewed.description}（请核对事实和语义）\n\n{preview.text}"
    if not live or not outputs:
        messagebox.showinfo("本机组合 · 预览", description, parent=app.root)
        if serial != panel.serial:
            return
        panel.finish("已预览 · 未写入。保持指令不变，点执行使用本稿。" if outputs else "仅预览 · 无交付动作。")
        if outputs:
            panel.preview = task, "composition", reviewed
        return
    path = None
    panel.preview = None
    if "file" in outputs:
        filename = filedialog.asksaveasfilename(
            title="请选择本机新的 TXT 文件，已有文件不会覆盖",
            defaultextension=".txt",
            filetypes=[("纯文本", "*.txt")],
            parent=app.root,
            confirmoverwrite=False,
        )
        if not filename:
            panel.finish("已取消，未执行")
            return
        path = Path(filename)
        try:
            check_path(path)
        except (OSError, Refused):
            panel.finish("目录不可用或文件已存在，未执行。请换一个新文件名。")
            return
        description += f"\n\n新文件 {path}"
    if serial != panel.serial or stop.is_set():
        return
    if not messagebox.askyesno(
        "确认本机交付", description + "\n\n按以上内容和目标执行吗？", default="no", parent=app.root
    ):
        panel.finish("已取消，未执行")
        return
    if serial != panel.serial or stop.is_set() or task != app.entry.get().strip():
        if serial == panel.serial:
            panel.finish("指令变化，未执行")
        return
    app.status.set("本机交付与核验中…")
    app.note.set("请勿切换焦点。停止后先核对实际结果。")

    def work():
        try:
            reviewed.runtime.deliver(preview, stop, approved=True, path=path)
            targets = "、".join(t for k, t in (("editor", "记事本"), ("file", "TXT")) if k in outputs)
            message = "全文核验一致 · " + targets
        except Exception as exc:
            message = str(exc) if isinstance(exc, Refused) else "交付中断，请核对实际结果"
            try:
                if reviewed.runtime.states(preview.run).get("write") == "verified":
                    message = "记事本已核验，TXT 未确认 · " + message
            except Exception:
                pass
        panel.events.put((serial, None, True, "composition_result", message, None))

    threading.Thread(target=work, daemon=True).start()
