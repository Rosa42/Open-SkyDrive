"""Explicitly opened, model-independent fallback shared by every pill mode."""

import logging
import os
from queue import Queue
import threading
import tkinter as tk
from tkinter import messagebox, ttk, simpledialog
from datetime import datetime
import uuid

from PIL import Image, ImageTk
import win32gui as gui
import win32api
from local_llama import DATA
from pill_focus import api, external
from screen_control.core import Journal, Refused, Request, KEYS, MOUSE, STATE, validate
from screen_control.windows import bind, receiver
from screen_control.worker import dispatch, locate, suggest
from screen_control.scene import View
from screen_control.loop import Controller, parse
from screen_control import knowledge
from screen_control.skills import Library, scope_for, template
from procedural_memory.pill_history import duplicate_hint, history_hint
from screen_control.traces import Trails, project
from screen_control.hybrid import Brief, Continuation, prepare, overlap
from screen_control.workflow import Flows, Plan, compile_plan
from freefall.private_dir import ensure_private_dir

ACTIONS = {
    "单击": "click",
    "双击": "double",
    "右击": "right",
    "上滚": "up",
    "下滚": "down",
    "输入文字": "type",
    "回车": "return",
    "Tab": "tab",
    "退格": "backspace",
    "Esc": "escape",
    "向左": "left",
    "向右": "right_arrow",
    "向上": "up_arrow",
    "向下": "down_arrow",
    "按控件名点击": "invoke",
    "按控件名填值": "set",
    "最小化": "minimize",
    "恢复": "restore",
}
GREEN = "#087e63"


def control_facts(*, require_direct=False):
    """Optional in-memory counters for one approved sequence. No screen acquisition."""
    if require_direct or os.environ.get("FREEFALL_CONTROL_FACTS") == "1":
        try:
            from adaptive.observation_memory import ObservationMemory

            return ObservationMemory(uuid.uuid4().hex)
        except Exception:
            return None
    return None


class ScreenPanel:
    def __init__(self, app, label="", *, job="", live=False):
        if not app.target or not external(app.target[0]):
            raise Refused("请先点击目标窗口，再回到药丸点「看屏」")
        self.w = bind(*app.target)
        ensure_private_dir(DATA, "Freefall screen control")
        self.journal = Journal(DATA / "screen.sqlite3")
        self.library = Library(DATA / "desktop-skills.db")
        self.trails = Trails(DATA / "desktop-traces.db")
        self.record_next = tk.BooleanVar(value=False)
        self.learning = False
        self.flows = Flows(self.library, self.journal)
        self.epoch = uuid.uuid4().hex
        self.view = View(self.w, self.epoch)
        self.app = app
        self.events = Queue()
        self.seq = 0
        self.frame = self.point = self.photo = None
        self.busy = ""
        self.closed = self.frozen = self.closing = False
        self.automatic = bool(live and job)
        self.job = tk.StringVar(value=job)
        self.stop_event = threading.Event()
        self.dialog = d = tk.Toplevel(app.root)
        d.title("Freefall  ·  本机看屏")
        d.attributes("-topmost", True)
        d.geometry(f"{min(d.winfo_screenwidth() - 48, 940)}x{min(d.winfo_screenheight() - 96, 756)}")
        d.minsize(650, 450)
        d.configure(bg="#f5f7f7", padx=14, pady=12)
        d.protocol("WM_DELETE_WINDOW", self.close)
        d.bind("<Escape>", lambda _: self.close())
        self.status = tk.StringVar(value="本机实时预览 · 先在画面选点，确认后执行单步")
        self.info = tk.StringVar()
        self.name = tk.StringVar(value=label)
        self.initial_label = label
        self.text = tk.StringVar()
        self.action = tk.StringVar(value="按控件名点击" if label else "单击")
        self.top = tk.Frame(d, bg=d["bg"])
        self.top.pack(fill="x", pady=(0, 9))
        self.button(self.top, "实时预览", self.resume)
        self.button(self.top, "屏幕实拍", self.snapshot)
        tk.Label(self.top, textvariable=self.info, bg=d["bg"], fg="#536460", anchor="w").pack(
            side="left", fill="x", expand=True
        )
        self.button(self.top, "停止并返回", self.close)
        footer = tk.Frame(d, bg=d["bg"])
        footer.pack(side="bottom", fill="x")
        tk.Label(
            footer, textvariable=self.status, bg=d["bg"], fg=GREEN, anchor="w", font=("Microsoft YaHei UI", -14)
        ).pack(fill="x", pady=8)
        first = tk.Frame(footer, bg=d["bg"])
        first.pack(fill="x", pady=(0, 6))
        tk.Label(first, text="目标名称", bg=d["bg"]).pack(side="left")
        ttk.Entry(first, textvariable=self.name, width=18).pack(side="left", padx=6, fill="x", expand=True)
        self.button(first, "自动定位", lambda: self.ocr(True))
        self.button(first, "OCR 找字", self.ocr)
        tk.Label(first, text="输入内容", bg=d["bg"]).pack(side="left")
        ttk.Entry(first, textvariable=self.text, width=18).pack(side="left", padx=6, fill="x", expand=True)
        last = tk.Frame(footer, bg=d["bg"])
        last.pack(fill="x")
        ttk.Combobox(last, textvariable=self.action, values=list(ACTIONS), state="readonly", width=14).pack(
            side="left", padx=(0, 8)
        )
        self.execute = self.button(last, "执行单步", self.submit, True)
        self.button(last, "辨认图标", self.classify)
        self.review = self.button(last, "已核对上一步", self.reviewed)
        tk.Label(last, text="截图仅在本机内存处理 · Esc 停止", bg=d["bg"], fg="#64716c").pack(side="right")
        auto = tk.Frame(footer, bg=d["bg"])
        auto.pack(fill="x", pady=(9, 0))
        tk.Label(auto, text="自主操作", bg=d["bg"]).pack(side="left")
        ttk.Entry(auto, textvariable=self.job).pack(side="left", padx=6, fill="x", expand=True)
        self.run_button = self.button(auto, "预览并运行", self.autonomous, True)
        self.knowledge_button = self.button(auto, "常识", self.show_knowledge)
        self.skill_button = self.button(auto, "技能 ▾", self.skill_menu)
        self.flow_button = self.button(auto, "流程 ▾", self.flow_menu)
        self.trace_button = self.button(auto, "轨迹 ▾", self.trace_menu)
        self.canvas = tk.Canvas(d, bg="#202929", highlightthickness=0, cursor="crosshair")
        self.canvas.pack(fill="both", expand=True)
        self.canvas.bind("<Button-1>", self.pick)
        self.canvas.bind("<Configure>", lambda _: self.draw())
        self.update_pending()
        app.busy = True
        app.layout(False)
        app.status.set("本机看屏 · 单步控制")
        self.view.start()
        d.after(3500, self.learn_pending)
        d.after(50, self.poll)

    @staticmethod
    def button(row, text, fn, primary=False):
        b = tk.Button(
            row,
            text=text,
            command=fn,
            bg=GREEN if primary else "#e3ebe9",
            fg="white" if primary else "#244038",
            relief="flat",
            padx=10,
            pady=4,
            cursor="hand2",
        )
        b.pack(side="left", padx=(0, 7))
        return b

    def update_pending(self):
        self.pending = self.journal.pending(self.w)
        self.execute.configure(state="disabled" if self.pending else "normal")
        self.run_button.configure(state="disabled" if self.pending else "normal")
        self.review.configure(state="normal" if self.pending else "disabled")
        if self.pending:
            self.status.set("上次操作待核对，请先查看实际结果。不会自动重发。")

    def reviewed(self):
        if self.busy or not self.pending:
            return
        if messagebox.askyesno(
            "核对实际结果",
            "已在目标应用核对上一步，允许开始新的操作吗？\n这不会自动重做上一步。",
            parent=self.dialog,
            default="no",
        ):
            self.journal.reviewed(self.w, self.pending[0])
            self.update_pending()
            self.resume()

    def background(self, kind, fn):
        def work():
            try:
                result = fn()
            except Exception as exc:
                result = str(exc) if isinstance(exc, Refused) else "操作中断 · " + type(exc).__name__
            self.events.put((kind, result))

        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        if self.closed:
            return
        if self.busy and win32api.GetAsyncKeyState(0x1B) & 0x8000:
            self.stop_event.set()
        while not self.events.empty():
            kind, result = self.events.get()
            if kind == "learned":
                self.learning = False
                if result is True:
                    self.trace_button.configure(text="轨迹 · 草稿 ▾")
                elif isinstance(result, str) and not self.busy:
                    self.status.set("整理中断，保留本机轨迹")
                continue
            if kind == "progress":
                self.app.status.set(result)
                continue
            self.busy = ""
            self.show()
            if kind == "concept" and not isinstance(result, str):
                job, binding = result
                if self.stop_event.is_set() or self.closing or job != self.job.get().strip():
                    self.status.set("任务已变化或已停止，请重新预览")
                else:
                    self.authorize(binding=binding)
                continue
            if kind == "skill" and not isinstance(result, str):
                if self.stop_event.is_set():
                    self.status.set("已停止匹配")
                else:
                    if isinstance(result, Brief):
                        self.authorize(flow=Plan(result.first.scope, (result.first,)), brief=result)
                    elif isinstance(result, Plan):
                        self.authorize(flow=result)
                    else:
                        self.authorize(skill=result)
                continue
            if kind in ("act", "loop"):
                self.update_pending()
                if kind == "loop" and isinstance(result, Continuation):
                    if not self.closing and not self.stop_event.is_set() and not self.pending:
                        self.resume()
                        self.job.set("")
                        self.status.set(f"首段已核验 · {result.provider} 建议后续步骤，等待复核")
                        self.authorize(flow=result.tail, continuation=result)
                        continue
                    result = "首段已核验，已停止后续执行"
                if kind == "loop" and not isinstance(result, str):
                    result, notice = result
                    for step in result:
                        logging.info(
                            "auto action=%s route=%s source=%s selection_ms=%d elapsed_ms=%d",
                            step.action_id,
                            step.route,
                            step.source,
                            step.selection_ms,
                            step.elapsed_ms,
                        )
                    result = f"已核验 {len(result)} 步 · " + " → ".join(step.route for step in result) + notice
                elif not isinstance(result, str):
                    logging.info("screen action=%s route=%s status=%s", self.action_id, result.route, result.status)
                    result = result.route + " · " + result.message
                if self.closing:
                    self.close()
                    self.app.note.set(result)
                    return
                self.resume()
                self.status.set(result)
                self.text.set("")
            elif isinstance(result, str):
                self.status.set(result)
                self.frozen = bool(self.frame)
            elif kind == "snapshot":
                self.display(result)
                self.status.set("实拍已冻结 · 选点后执行，派发前会重新取景核对")
            elif kind in ("ocr", "suggest"):
                label, route, self.point = result
                if self.name.get().strip() != label:
                    self.resume()
                    self.status.set("名称已变更，请重新定位")
                    continue
                self.action.set("单击" if route == "P2" else "按控件名点击")
                self.draw()
                self.status.set(
                    {"P0": "可直接调用控件", "P1": "找到控件，将检查命中点", "P2": "已定位 OCR 候选"}[route]
                    + " · 确认后执行单步"
                )
        if not self.frozen and not self.busy:
            frame = self.view.frame()
            if frame is not None and (self.frame is None or frame.seq > self.seq):
                self.seq = frame.seq
                self.display(frame)
                if self.automatic and self.frame and not self.pending:
                    self.automatic = False
                    self.dialog.after_idle(self.autonomous)
                elif self.initial_label and self.frame and not self.pending:
                    self.initial_label = ""
                    self.ocr(True)
            elif frame is None:
                self.frame = None
                self.canvas.delete("all")
                self.info.set("已最小化 · 可选恢复" if gui.IsIconic(self.w.hwnd) else "等待取景 · 也可选屏幕实拍")
        self.dialog.after(35, self.poll)

    def display(self, frame):
        try:
            frame.fresh(self.w, self.epoch)
        except Refused as e:
            self.status.set(str(e))
            return
        self.frame = frame
        self.draw()

    def draw(self):
        if self.frame is None or self.closed:
            return
        canvas = self.canvas
        cw, ch = canvas.winfo_width(), canvas.winfo_height()
        im = self.frame.image
        ratio = min(cw / im.width, ch / im.height, 2)
        w, h = max(1, int(im.width * ratio)), max(1, int(im.height * ratio))
        self.origin = ((cw - w) // 2, (ch - h) // 2)
        self.photo = ImageTk.PhotoImage(im.resize((w, h), Image.Resampling.BILINEAR))
        canvas.delete("all")
        canvas.create_image(*self.origin, anchor="nw", image=self.photo)
        if self.point:
            x, y = (self.origin[0] + self.point[0] * w / im.width, self.origin[1] + self.point[1] * h / im.height)
            canvas.create_oval(x - 9, y - 9, x + 9, y + 9, outline="#ff5231", width=3)
            canvas.create_oval(x - 2, y - 2, x + 2, y + 2, fill="#ff5231", outline="white")
        mode = "冻结" if self.frozen else "实时"
        self.info.set(f"{mode} · {gui.GetWindowText(self.w.hwnd)[:26]} · PID {self.w.pid}")

    def pick(self, event):
        if self.busy or not self.frame:
            return
        try:
            self.frame.fresh(self.w, self.epoch, 30 if self.frozen else 2)
            self.point = self.frame.point(
                event.x - self.origin[0], event.y - self.origin[1], self.photo.width(), self.photo.height()
            )
        except Refused as e:
            self.status.set(str(e))
            return
        self.frozen = True
        if ACTIONS[self.action.get()] not in MOUSE:
            self.action.set("单击")
        self.draw()
        self.status.set(f"已选点 {self.point} · 仅点击「执行单步」并确认后才会操作")

    def resume(self):
        if self.busy:
            return
        self.point = self.frame = self.photo = None
        self.canvas.delete("all")
        self.frozen = False
        self.status.set("等待核对上次操作" if self.pending else "实时预览 · 在画面选点，或按名称调用控件")

    def hide(self, clear_screen=True):
        self.dialog.withdraw()
        if clear_screen:
            self.app.root.withdraw()
        else:
            self.app.status.set("执行中 · Esc 停止")
        self.app.root.update_idletasks()
        if not gui.IsIconic(self.w.hwnd):
            api.SetForegroundWindow(self.w.hwnd)

    def show(self):
        self.app.status.set("本机看屏 · 单步控制")
        self.app.root.deiconify()
        self.dialog.deiconify()
        self.dialog.lift()

    def snapshot(self):
        if self.busy:
            return
        self.point = self.frame = None
        self.canvas.delete("all")
        self.frozen = True
        self.busy = "snapshot"
        self.hide()
        self.dialog.after(220, lambda: self.background("snapshot", lambda: self.view.samples.call((self.seq, True))))

    def skill_menu(self):
        if self.busy:
            return
        try:
            scope = scope_for(self.w)
            items = self.library.active(scope)
            if len(items) > 20:
                term = simpledialog.askstring("筛选技能", "输入技能关键词", parent=self.dialog)
                if not term:
                    return
                import guide_index

                items = {k: items[k] for k in guide_index.Index(items).search(term)}
            m = tk.Menu(self.dialog, tearoff=0)
            m.add_command(label="保存当前步骤为技能…", command=self.save_skill)
            m.add_separator()
            for name, version in sorted(set(items.values())):
                skill = self.library.load(scope, name, version)
                count, rate, created, last = self.library.stats(skill)
                success = "暂无" if rate is None else f"{rate:.0%}"

                def date(t):
                    return datetime.fromtimestamp(t).strftime("%m-%d %H:%M") if t else "暂无"

                title = (
                    f"{name} v{version} · {count} 次 · 核验成功 {success} · 创建 {date(created)} · 上次 {date(last)}"
                )
                m.add_command(label=title, command=lambda n=name: self.job.set("运行技能 " + n))
            m.tk_popup(self.skill_button.winfo_rootx(), self.skill_button.winfo_rooty() + 28)
        except Refused as e:
            self.status.set(str(e))

    def save_skill(self):
        try:
            steps = parse(self.job.get().strip())
            if any(step.label.startswith("@") for step in steps):
                raise Refused("保存技能时请使用已核对的实际控件名")
            names = simpledialog.askstring(
                "保存技能", "输入名称，可用逗号附加别名。输入内容将替换为参数，同名保存新版本。", parent=self.dialog
            )
            if not names:
                return
            name, *aliases = [s.strip() for s in names.replace("，", ",").split(",")]
            skill = self.library.publish(scope_for(self.w), name, steps, aliases)
            self.status.set(f"已保存 {skill.name} v{skill.version} · {len(skill.slots)} 个输入参数")
        except Refused as e:
            self.status.set(str(e))

    def learn_pending(self):
        if self.closed:
            return
        if not self.busy and not self.learning:
            self.learning = True
            self.background("learned", self.trails.learn)
        self.dialog.after(8000, self.learn_pending)

    def trace_menu(self):
        if self.busy:
            return
        try:
            drafts = self.trails.drafts(scope_for(self.w))
        except Refused as e:
            self.status.set(str(e))
            return
        menu = tk.Menu(self.dialog, tearoff=0)
        menu.add_checkbutton(label="仅记录下一次自主任务（本机）", variable=self.record_next)
        menu.add_separator()
        if not drafts:
            menu.add_command(label="暂无草稿 · 空闲时自动整理", state="disabled")
        for draft in drafts:
            menu.add_command(
                label=f"审核 {draft.name} · {draft.count} 次", command=lambda d=draft: self.review_draft(d)
            )
        self.trace_button.configure(text="轨迹 ▾")
        menu.tk_popup(self.trace_button.winfo_rootx(), self.trace_button.winfo_rooty() + 28)

    def review_draft(self, draft):
        if self.busy:
            return
        summary = "\n".join(
            s.summary()
            if s.kind == "invoke"
            else ("填写" if s.kind == "set" else "键入") + f"「{s.label}」← 运行时参数"
            for s in draft.steps
        )
        try:
            if scope_for(self.w) != draft.scope:
                raise Refused("应用已变化，请重新查看轨迹")
        except (Refused, OSError, gui.error):
            self.status.set("应用已变化，请重新查看轨迹")
            return
        try:
            hint = duplicate_hint(self.library.path, draft.scope, template(draft.steps))
        except Refused:
            # An older draft may no longer be publishable. Still allow review and discard.
            hint = ""
        if hint:
            summary += "\n\n" + hint
        answer = messagebox.askyesnocancel(
            "复核本机轨迹",
            f"{draft.scope} · {draft.count} 次\n\n{summary}\n\n是 · 命名并发布到本机\n否 · 丢弃草稿及样本\n取消 · 保留待审",
            default="cancel",
            parent=self.dialog,
        )
        if answer is None:
            return
        if not answer:
            if messagebox.askyesno("丢弃草稿", "确认移除这组本机样本？", default="no", parent=self.dialog):
                self.trails.discard(draft)
            return
        name = simpledialog.askstring(
            "发布本机技能", "确认技能名称，不能覆盖已有技能", initialvalue=draft.name, parent=self.dialog
        )
        if not name:
            return
        try:
            if scope_for(self.w) != draft.scope:
                raise Refused("应用已变化")
            skill = self.trails.publish(self.library, draft, name, approved=answer)
            self.status.set(f"已发布 {skill.name} v{skill.version} · 可从技能菜单运行")
        except Refused as e:
            self.status.set(str(e))

    def flow_menu(self):
        if self.busy:
            return
        menu = tk.Menu(self.dialog, tearoff=0)
        menu.add_command(label="编排技能流程…", command=lambda: self.job.set("流程 初检 → 等待 Ready → 后续"))
        menu.add_command(label="4B 规划…", command=lambda: self.job.set("规划 初检 然后 后续"))
        menu.add_command(label="端云协同…", command=lambda: self.job.set("协同 初检 → 后续"))
        for key, cursor, _state in self.flows.open(self.w):
            menu.add_separator()
            menu.add_command(label=f"继续 {key[:7]} · 已核验 {cursor} 步", command=lambda k=key: self.resume_flow(k))
            menu.add_command(label=f"取消 {key[:7]}", command=lambda k=key: self.resume_flow(k, True))
        menu.tk_popup(self.flow_button.winfo_rootx(), self.flow_button.winfo_rooty() + 28)

    def resume_flow(self, key, cancel=False):
        if self.busy:
            return
        try:
            if cancel:
                if messagebox.askyesno(
                    "取消流程", "不再运行剩余步骤？已派发的动作仍需核对。", default="no", parent=self.dialog
                ):
                    self.flows.cancel(self.w, key)
                    self.status.set("已取消流程")
            elif not self.pending:
                self.authorize(flow=self.flows.resume(self.w, key))
        except Refused as e:
            self.status.set(str(e))

    def show_knowledge(self):
        if self.busy:
            return
        job = self.job.get().strip()
        try:
            goal = " ".join(s.label for s in parse(job))
        except Refused:
            goal = "" if job.startswith(("填写", "填入", "键入")) else job[:256]
        messagebox.showinfo("本机应用常识", knowledge.describe(knowledge.scope_of(self.w), goal), parent=self.dialog)

    def autonomous(self):
        if self.closed or self.busy or self.pending:
            return
        job = self.job.get().strip()
        if job.startswith(("流程 ", "规划 ", "协同 ")):
            self.busy = "skill"
            self.stop_event.clear()
            self.status.set("正在编排技能和等待条件…")
            compiler = prepare if job.startswith("协同 ") else compile_plan
            self.background("skill", lambda: compiler(self.library, scope_for(self.w), job))
            return
        if job.startswith(("匹配技能", "运行技能")):
            self.busy = "skill"
            self.stop_event.clear()
            self.status.set("正在匹配本机技能…")
            self.background(
                "skill",
                lambda: self.library.resolve(scope_for(self.w), job[4:].strip(" ：:"), fuzzy=job.startswith("匹配")),
            )
            return
        try:
            steps = parse(job)
            if any(s.label.startswith("@") for s in steps):
                if len(steps) != 1 or self.record_next.get():
                    raise Refused("控件概念只用于单步预览执行。录制或多步请使用实际控件名")
                self.busy = "concept"
                self.stop_event.clear()
                self.status.set("正在核对当前应用和 UIA 控件…")

                def locate_concept():
                    snap = self.view.read(self.stop_event)
                    snap.frame.fresh(self.w, self.epoch)
                    return job, knowledge.resolve(scope_for(self.w), steps[0], snap)

                self.background("concept", locate_concept)
                return
        except Refused as e:
            self.status.set(str(e))
            return
        self.authorize()

    def authorize(self, skill=None, flow=None, *, brief=None, continuation=None, binding=None):
        args = []
        record = self.record_next.get()
        try:
            bound = skill or flow
            if binding:
                if record or scope_for(self.w) != binding.scope or binding.window != self.w:
                    raise Refused("录制状态或应用已变化，请重新预览")
                steps = (binding.step,)
            elif bound:
                if scope_for(self.w) != bound.scope:
                    raise Refused("窗口或应用已变化，请重新绑定")
                for field in bound.slots:
                    answer = simpledialog.askstring(
                        skill.name if skill else "流程参数", f"请输入「{field}」的值", parent=self.dialog
                    )
                    if answer is None:
                        return
                    args.append(answer)
                steps = bound.bind(args)
            else:
                steps = parse(self.job.get().strip())
            if record:
                project(steps)
            title = gui.GetWindowText(self.w.hwnd)
        except Refused as e:
            self.status.set(str(e))
            return
        self.busy = "confirm"
        self.stop_event.clear()
        plan = "\n".join(f"{i}. {step.summary()}" for i, step in enumerate(steps, 1))
        if binding:
            plan = f"{binding.requested.label} → UIA「{binding.item.label}」\n" + plan
        scope = knowledge.scope_of(self.w)
        hints = knowledge.context(
            knowledge.recall(scope, " ".join(s.label for s in steps), steps[0].kind if steps else "")
        )
        if hints:
            plan += "\n\n本机交互提示（以实际界面为准）\n" + hints
        if skill:
            plan = f"技能 {skill.name} v{skill.version}\n" + plan
            history = history_hint(self.library.path, skill.scope, skill.name, skill.version)
            if history:
                plan += "\n\n" + history
        if flow:
            plan = f"{flow.title}\n从第 {flow.cursor + 1} 步继续\n" + plan
        if brief:
            plan += (
                "\n\n同时允许向 OpenCode Go · DeepSeek 发送以下内容以规划后续？"
                f"\n目标「{brief.goal}」\n编号候选 "
                + "、".join(f"{i} {s}" for i, s in brief.data["skills"].items())
                + "\n不发送本机输入参数和屏幕。云端失败时用本机 4B。后续需另行确认。"
            )
        if continuation:
            plan = f"首段已核验 · {continuation.provider} 提议的后续操作\n" + plan
        if record:
            if brief:
                plan += "\n本次仅录制首段。"
            plan += "\n\n仅本次录制 · 本机保留控件名、期望标签和操作路径，输入值不保存。请确认标签中无私人内容。"
        route = "只用已匹配的 UIA 控件，变化时停止。" if binding else "优先 UIA，必要时按截图操作。"
        accepted = messagebox.askyesno(
            "确认自主操作",
            f"{title[:64]} · PID {self.w.pid}\n\n{plan}\n\n允许本机 4B 逐步选控件并执行？\n{route}Esc 停止。",
            parent=self.dialog,
            default="no",
        )
        if not accepted:
            self.busy = ""
            self.status.set("首段已核验，后续已取消" if continuation else "已取消，未执行")
            return
        self.busy = "loop"
        self.record_next.set(False)
        if brief:
            self.job.set("")
        self.hide(clear_screen=False)
        require_direct = os.environ.get("FREEFALL_REQUIRE_DIRECT_CONTROL") == "1"
        facts = control_facts(require_direct=require_direct)
        self.fact_stats = {}
        control = Controller(
            self.journal,
            self.stop_event,
            lambda text: self.events.put(("progress", text)),
            binding=binding,
            facts=facts,
            require_direct=require_direct,
        )

        def execute_steps():
            try:
                if flow:
                    return self.flows.run(self.w, flow, args, control, self.view, self.epoch)
                if skill:
                    return self.library.run(skill, args, control, self.view, self.w, self.epoch, uuid.uuid4().hex)
                return control.run(steps, self.view, self.w, self.epoch)
            finally:
                if facts is not None:
                    try:
                        facts.discard(close=True)
                        self.fact_stats = facts.stats
                    except Exception:
                        self.fact_stats = {"error": 1}

        def prefix():
            if scope_for(self.w) != brief.first.scope:
                raise Refused("窗口或应用已变化，未发起协同")
            control.report("本机先行 · 云端并行规划")
            return overlap(self.library, brief, execute_steps, self.stop_event, approved=accepted)

        def run():
            if brief:
                result = prefix()
                if record:
                    try:
                        self.trails.record(self.journal, self.w, steps, result.prefix)
                    except Exception:
                        raise Refused("首段已核验，录制失败，请单独指定剩余步骤") from None
                return result
            receipts = execute_steps()
            notice = ""
            if record:
                try:
                    self.trails.record(self.journal, self.w, steps, receipts)
                    notice = " · 轨迹已保存，空闲时整理"
                except Exception:
                    notice = " · 未保存轨迹，请核对动作回执"
            if continuation:
                receipts = continuation.prefix + receipts
                notice += " · 后续规划 " + continuation.provider
            if facts is not None:
                counts = self.fact_stats
                notice += (
                    f" · 本段直接观察 {counts.get('direct', 0)} 次"
                    f" · 连续可见 {counts.get('continued', 0)} 次"
                    f" · 未知 {counts.get('unknown', 0)} 次"
                )
            return receipts, notice

        self.dialog.after(220, lambda: self.background("loop", run))

    def ocr(self, automatic=False):
        label = self.name.get().strip()
        if self.busy or self.frame is None or not label:
            self.status.set("请先取景并填写目标名称")
            return
        self.frozen = True
        self.busy = "suggest" if automatic else "ocr"
        self.point = None
        self.status.set("正在查询控件与本机画面…" if automatic else "本机 PP-OCRv5 正在定位…")
        frame = self.frame
        self.background(
            self.busy, lambda: (label, *suggest(frame, label)) if automatic else (label, "P2", locate(frame, label))
        )

    def classify(self):
        if self.busy or not self.frame or not self.point:
            self.status.set("请先点选图标中心")
            return
        from screen_control.icons import hint

        self.busy = "hint"
        frame, point = self.frame, self.point
        self.background("hint", lambda: "图标参考 · " + hint(frame, point) + " · 不会自动点击")

    def submit(self):
        if self.busy or self.pending:
            return
        action = self.action.get()
        kind = ACTIONS[action]
        req = Request(
            self.w,
            kind,
            point=self.point,
            text=self.text.get() if kind in ("set", "type") else "",
            label=self.name.get().strip() if kind in ("set", "invoke") else "",
        )
        try:
            validate(req)
            if kind not in STATE:
                if not self.frame:
                    raise Refused("请等待实时画面或使用屏幕实拍")
                self.frame.fresh(self.w, self.epoch, 30 if self.frozen else 2)
            focus = receiver(self.w) if kind in KEYS or kind == "type" else None
            title = gui.GetWindowText(self.w.hwnd)
        except Exception as e:
            self.status.set(str(e) if isinstance(e, Refused) else "请重新绑定目标窗口")
            return
        self.frozen = True
        self.busy = "confirm"
        self.stop_event.clear()
        detail = req.label or (str(req.point) if kind in MOUSE else "")
        if req.text:
            detail += f" · {len(req.text)} 字符"
        if not messagebox.askyesno(
            "确认本机操作",
            f"{title[:64]}  ·  PID {self.w.pid}\n{action}  {detail}\n\n只执行这一个动作吗？",
            parent=self.dialog,
            default="no",
        ):
            self.busy = ""
            self.resume()
            return
        self.action_id = req.action_id
        self.busy = "act"
        # Only remove the stop control when it could mask the intended hit
        # point or change the pixels of a physical desktop capture.
        self.hide(clear_screen=kind in MOUSE or kind == "invoke")
        frame = self.frame
        self.dialog.after(
            200,
            lambda: self.background(
                "act", lambda: dispatch(self.journal.path, req, frame, self.epoch, focus, self.stop_event)
            ),
        )

    def close(self):
        self.stop_event.set()
        if self.busy in ("act", "loop"):
            self.closing = True
            self.app.status.set("正在停止…")
            self.status.set("已请求停止，正在核对登记状态…")
            return
        self.closed = True

        threading.Thread(target=self.view.close, daemon=True).start()
        self.dialog.destroy()
        self.app.screen = None
        self.app.busy = False
        self.app.status.set("Control computer")
        self.app.root.deiconify()
        self.app.layout(True)
        self.app.note.set("已停止本机看屏 · 截图未保存")
