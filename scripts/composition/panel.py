"""Tk front end. Parsing and approvals run locally. Model and desktop workers never call Tk."""

from dataclasses import dataclass
from pathlib import Path
import re
import threading
from tkinter import filedialog, messagebox, simpledialog

import local_llama
from .engine import Refused, Runtime, Preview, check_path, check_stop
from .local import Local
from . import parallel
from .recipes import Store
from .planner import BY_ID, parse, compile_graph, propose
from .recovery import Gate, pending, resume, cancel, OPEN, WRITE, FILE


@dataclass(frozen=True, repr=False)
class Reviewed:
    runtime: Runtime
    preview: Preview
    description: str
    gate: Gate | None = None
    optional: bool = False
    recipe: str = ""
    record: bool = False


def conditions(task):
    wait = re.match(r"等待出现「([^」]{1,80})」后[，,]\s*", task)
    if wait:
        task = task[wait.end() :]
    optional = re.match(r"若\s*TXT\s*已存在则跳过保存[，,]\s*", task, re.I)
    if optional:
        task = task[optional.end() :]
    if re.search("等待出现|已存在则", re.split(r"(?:原文|素材)\s*[:：]", task, maxsplit=1)[0]):
        raise Refused("请将等待和文件条件放在组合指令开头")
    request = parse(task)
    if (wait and not request.scope.outputs) or (optional and request.scope.outputs != frozenset({"editor", "file"})):
        raise Refused("等待需要指定交付目标，条件跳过需同时指定记事本和 TXT")
    return request, wait[1] if wait else "", bool(optional)


def build(request, window, stop, wait="", optional=False, *, remote_request=None, recipe="", record=False):
    local_llama.prepare()
    runtime = Runtime(local_llama.DATA / "composition.db", Local(window))
    provider = ""
    if remote_request is not None:
        fence, stamp, required = remote_request
        result = parallel.plan(
            runtime,
            request,
            stop,
            fence=fence,
            stamp=stamp,
            approved=True,
            cloud=parallel.remote,
            require_cloud=required,
        )
        preview = result.preview
        graph = preview.graph
        provider = "DeepSeek 规划" if result.provider == "cloud" else "云端不可用或方案未通过，本机 4B 规划"
        steps = result.steps
    else:
        if recipe:
            answer = Store(runtime).resolve(recipe, request, wait=bool(wait), optional=optional)
            provider = f"已审核技能「{recipe}」"
        else:
            answer = propose(request)
        check_stop(stop)
        graph = compile_graph(request, answer)
        preview = runtime.preview(graph, stop, provided=request.provided)
        steps = answer["steps"]
    labels = [BY_ID[i].name for i in steps]
    if request.scope.source == "selection":
        labels.insert(0, "读取已确认的选区")
    elif request.provided:
        labels.insert(0, "使用所附原文")
    if wait:
        labels.append(f"等待原窗口出现「{wait}」")
    if "editor" in graph.scope.outputs:
        labels.append("写入新记事本并核验")
    if "file" in graph.scope.outputs:
        labels.append("新建 TXT 并核验（已有则跳过）" if optional else "独立新建 TXT 并核验")
    elif "editor" in graph.scope.outputs:
        labels.append("不自动保存")
    else:
        labels.append("仅预览")
    if provider:
        labels.insert(0, provider)
    if record:
        labels.insert(0, "本次核验成功后仅记录步骤结构，不保存内容")
    return Reviewed(
        runtime, preview, " → ".join(labels), Gate(window, wait) if wait else None, optional, recipe, record
    )


def manage(panel, task, live):
    import time

    app = panel.app
    if app.busy or panel.record is not None:
        app.note.set("请先结束当前任务或录制。")
        return
    local_llama.prepare()
    store = Store(Runtime(local_llama.DATA / "composition.db", Local()))
    if task.startswith("组合技能"):
        lines = []

        def date(value):
            return time.strftime("%Y-%m-%d %H:%M", time.localtime(value)) if value else "未调用"

        for name in store.search(task.removeprefix("组合技能").strip()):
            info = store.stats(name)
            lines.append(
                f"{name} · 调用 {info['calls']} · 核验成功率 {info['success_rate']:.0%}\n创建 {date(info['created'])} · 最近 {date(info['last_used'])}"
            )
        messagebox.showinfo(
            "本机组合技能",
            "\n\n".join(lines) or "暂无匹配技能。先用「记录组合 」执行任务，再「审核组合」。",
            parent=app.root,
        )
        return
    keys = store.drafts()[:10]
    if not keys:
        app.note.set("没有待审核的组合技能。")
        return
    choices = [store.draft(k).describe() for k in keys]
    details = "\n\n".join(f"{i + 1}. {text}" for i, text in enumerate(choices))
    if not live:
        messagebox.showinfo("待审核组合技能", details, parent=app.root)
        return
    number = simpledialog.askinteger(
        "审核组合", details + "\n\n请输入要审核的序号", minvalue=1, maxvalue=len(keys), parent=app.root
    )
    if not number:
        return
    name = simpledialog.askstring("命名技能", "请输入本机技能名称，勿包含敏感信息", parent=app.root)
    if name and messagebox.askyesno(
        "确认发布到本机",
        f"{name}\n{choices[number - 1]}\n\n回放仍需重新授权。确认保存？",
        parent=app.root,
        default="no",
    ):
        store.publish(keys[number - 1], name, approved=True)
        app.note.set(f"已发布。可使用「回放组合 {name} 新任务」")


def submit(panel, task, live):
    app = panel.app
    if panel.record is not None:
        app.note.set("请先结束旧版指南录制。")
        return
    hybrid = task.startswith("协同组合 ")
    raw = task.partition(" ")[2].strip()
    record = task.startswith("记录组合 ")
    recipe = ""
    if task.startswith("回放组合 "):
        recipe, _, raw = raw.partition(" ")
        if not recipe or not raw.strip():
            app.note.set("请使用「回放组合 技能名 新任务」")
            return
    required = hybrid and raw.startswith("仅云规划 ")
    try:
        request, wait, optional = conditions(raw.removeprefix("仅云规划 ") if required else raw)
    except Refused as exc:
        app.note.set(str(exc))
        return
    panel.serial += 1
    serial = panel.serial
    stop = panel.composition_stop = threading.Event()
    app.busy = True
    app.layout(True)
    app.entry.configure(state="readonly")
    app.status.set("端云协同 · 组合规划" if hybrid else "本机 4B · 组合规划")
    app.note.set("正文在本机处理，审核前不会打开记事本或写文件。")
    panel.log("local.start", mode="compose", chars=len(task))
    if live and panel.preview and panel.preview[0] == task and isinstance(panel.preview[2], Reviewed):
        show(panel, serial, task, live, panel.preview[2])
        return
    panel.preview = None
    remote_request = None
    window = None
    if request.scope.source == "selection" or wait:
        import win32gui as gui
        from screen_control.windows import bind

        if not app.target:
            panel.finish("请先选择要观察或读取选区的目标窗口。")
            return
        try:
            window = bind(*app.target)
            title = gui.GetWindowText(window.hwnd)
        except Exception:
            panel.finish("目标窗口已变化，请重新选择。")
            return
        scope = "在本机用 UIA 和截图观察此窗口" if wait else "只读取这个窗口内的选中文字，在本机处理"
        if wait and request.scope.source == "selection":
            scope += "，并读取其中的选区"
        if not messagebox.askyesno(
            "确认观察窗口" if wait else "确认读取选区",
            f"{title[:70]} · PID {window.pid}\n{scope}。继续吗？",
            parent=app.root,
            default="no",
        ):
            panel.finish("未读取，已取消")
            return
        if serial != panel.serial or stop.is_set():
            return

    if hybrid:
        import json

        details = json.dumps(parallel.payload(request), ensure_ascii=False)
        fallback = "云端失败时停止，等待重新规划。" if required else "云端失败时由本机规划。"
        if not messagebox.askyesno(
            "确认端云组合",
            f"只向 OpenCode Go 的 DeepSeek 发送以下目标和候选。{fallback}\n\n{details}\n\n确认发送并开始本机处理？",
            parent=app.root,
            default="no",
        ):
            panel.finish("未发起协同，已取消")
            return
        if serial != panel.serial or stop.is_set() or app.entry.get().strip() != task:
            return
        if not getattr(panel, "planning_fence", None):
            panel.planning_fence = parallel.Fence()
        remote_request = (panel.planning_fence, panel.planning_fence.issue(), required)

    def work():
        try:
            reviewed = build(
                request, window, stop, wait, optional, remote_request=remote_request, recipe=recipe, record=record
            )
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
            check_path(path, allow_existing=reviewed.optional)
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
            from functools import partial

            deliver = reviewed.runtime.deliver
            if reviewed.recipe:
                deliver = partial(Store(reviewed.runtime).deliver, reviewed.recipe)
            states = deliver(
                preview, stop, approved=True, path=path, gate=reviewed.gate, skip_existing=reviewed.optional
            )
            message = outcome(states, outputs)
            if reviewed.record:
                try:
                    store = Store(reviewed.runtime)
                    key = store.record(preview, approved=True)
                    message += " · 可输入「审核组合」" if key in store.drafts() else " · 已匹配现有技能"
                except Exception:
                    message += " · 未记录技能，请勿重复交付"
        except Exception as exc:
            message = str(exc) if isinstance(exc, Refused) else "交付中断，请核对实际结果"
            try:
                if reviewed.runtime.states(preview.run).get("write") == "verified":
                    message = "记事本已核验，TXT 未确认 · " + message
            except Exception:
                pass
            message += " · 可输入「恢复组合」核对"
        panel.events.put((serial, None, True, "composition_result", message, None))

    threading.Thread(target=work, daemon=True).start()


def outcome(states, outputs):
    if "skipped" in states.values():
        return "记事本全文核验一致 · 已有 TXT 按条件跳过，未修改"
    return "全文核验一致 · " + "、".join(t for k, t in (("editor", "记事本"), ("file", "TXT")) if k in outputs)


def recovery_dialog(panel, *, live=False):
    """A recovery approval never grants an additional output or a replacement draft."""
    app = panel.app
    if app.busy or panel.record is not None:
        return
    local_llama.prepare()
    rt = Runtime(local_llama.DATA / "composition.db", Local())
    choices = pending(rt)
    if not choices:
        app.note.set("没有待恢复的组合交付。")
        return

    def label(t):
        return (
            t.run[:8]
            + f" v{t.revision}  "
            + "、".join(
                f"{name} {t.states[t.actions[op]]}"
                for op, name in ((OPEN, "新页"), (WRITE, "正文"), (FILE, "文件"))
                if op in t.actions
            )
        )

    lines = "\n".join(f"{i}  {label(t)}" for i, t in enumerate(choices, 1))
    if not live:
        messagebox.showinfo("组合断点 · 只读", lines + "\n点执行可补充输入、恢复或取消。", parent=app.root)
        return
    number = simpledialog.askinteger("恢复组合", lines + "\n输入序号查看，输入负序号取消剩余交付。", parent=app.root)
    if not number or abs(number) > len(choices):
        return
    t = choices[abs(number) - 1]
    if number < 0:
        if messagebox.askyesno(
            "取消剩余交付", label(t) + "\n保留已发生的操作和待核对记录。确定吗？", parent=app.root, default="no"
        ):
            cancel(rt, t, approved=True)
            app.note.set("已取消剩余交付。")
        return
    text = simpledialog.askstring("补充批准稿", "请粘贴原批准的完整正文，系统仅保存了校验信息。", parent=app.root)
    if not text:
        return
    description = label(t) + "\n" + text
    gate = None
    if t.waiting or t.selection:
        from screen_control.windows import bind

        if not app.target:
            raise Refused("请回到当时的来源窗口")
        window = bind(*app.target)
        rt.io.window = window
        description += f"\n核对原窗口 PID {window.pid}"
        if t.selection:
            description += " 和选中文字"
        if t.waiting:
            phrase = simpledialog.askstring("原等待条件", "请补充原等待文字", parent=app.root)
            if not phrase:
                return
            gate = Gate(window, phrase)
            description += f"\n本机观察窗口，等待「{phrase}」"
    path = None
    retarget = rebind = False
    if FILE in t.actions:
        chosen = filedialog.asksaveasfilename(
            title="选择原 TXT 去向或新的未占用路径", parent=app.root, defaultextension=".txt", confirmoverwrite=False
        )
        if not chosen:
            return
        path = Path(chosen)
        if t.states[t.actions[FILE]] in ("waiting", "blocked"):
            retarget = messagebox.askyesno(
                "确认路径", "这是新去向吗？选否将严格核对原路径。", parent=app.root, default="no"
            )
        description += ("\n改存 " if retarget else "\n原路径 ") + str(path)
        if t.optional:
            description += "（存在则跳过）"
    if (
        WRITE in t.actions
        and t.states[t.actions[WRITE]] in ("waiting", "blocked")
        and t.states[t.actions[OPEN]] == "verified"
    ):
        rebind = messagebox.askyesno(
            "重新绑定", "是否改为新建另一个空白记事本？选否仅复用原空白页。", parent=app.root, default="no"
        )
        description += "\n另开新空白页" if rebind else "\n激活并复核原空白页"
    if not messagebox.askyesno(
        "确认恢复", description + "\n核对回执，仅执行未完成部分吗？", parent=app.root, default="no"
    ):
        return
    panel.serial += 1
    serial = panel.serial
    panel.preview = None
    app.busy = True
    app.entry.configure(state="readonly")
    stop = panel.composition_stop = threading.Event()
    app.status.set("正在核对断点…")

    def work():
        try:
            states = resume(
                rt, t, stop, text=text, path=path, approved=True, rebind=rebind, retarget=retarget, gate=gate
            )
            outputs = {name for op, name in ((WRITE, "editor"), (FILE, "file")) if op in t.actions}
            message = outcome(states, outputs)
        except Exception as exc:
            message = str(exc) if isinstance(exc, Refused) else "恢复中断，请核对原任务"
        panel.events.put((serial, None, True, "composition_result", message, None))

    threading.Thread(target=work, daemon=True).start()
