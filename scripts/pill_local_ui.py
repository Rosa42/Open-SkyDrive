"""Local mode for the desktop pill. Plans are data; only this UI can approve a run."""
from datetime import datetime
import json
import os
from queue import Queue
import threading
import time
import uuid
import tkinter as tk
from tkinter import messagebox, simpledialog

import local_guides as guides
import notepad_story
from local_llama import LocalError, DATA, prepare
import pill_browser
import research
from observer.panel import Perception

BG = "#f8f8f8"
GREEN = "#087e63"
LOCAL, HYBRID, DESKTOP = "本机 Qwen 4B", "端云协同", "云端桌面"


class LocalPanel:
    def __init__(self, app):
        self.app = app
        self.selected = LOCAL
        self.research_stop = None
        self.story_stop = None
        self.composition_stop = None
        self.last_report = None
        self.events = Queue()
        self.serial = 0
        self.pending = None
        self.record = None
        self.preview = None
        self.log_path = None
        self.frame = tk.Frame(app.panel, bg=BG)
        self.frame.pack(fill="x", pady=(0,7))
        self.switch = tk.Menubutton(self.frame, text=LOCAL + " ▾", bg=BG, fg=GREEN, padx=0,
                        cursor="hand2", font=("Microsoft YaHei UI", -13, "bold"))
        menu = tk.Menu(self.switch, tearoff=0, font=("Microsoft YaHei UI", -13))
        for option in (LOCAL, HYBRID, DESKTOP):
            menu.add_command(label=option, command=lambda value=option: self.mode(value))
        self.switch.configure(menu=menu)
        self.switch.pack(side="left")
        self.library = self.button("我的指南 ▾", self.choose)
        self.record_btn = self.button("记录步骤", self.toggle_record)
        self.reports_btn = self.button("报告", self.show_reports)
        self.reports_btn.pack_forget()
        self.perception = Perception(self)

    def log(self, event, **fields):
        # Metadata only, in the same directory as the existing pill diagnostics.
        try:
            if event == "local.start":
                self.log_path = None
                prepare()
                from freefall.private_dir import make_private_dir
                folder = DATA.parent / "diagnostics"
                make_private_dir(folder)
                name = datetime.now().strftime("%Y%m%d-%H%M%S-") + uuid.uuid4().hex[:8]
                self.log_path = folder / (name + ".jsonl")
                self.started = time.monotonic()
            if self.log_path:
                row = dict(event=event, time=datetime.now().astimezone().isoformat(),
                           ms=round(1000*(time.monotonic()-self.started)), **fields)
                with self.log_path.open("a",encoding="utf8") as out:
                    out.write(json.dumps(row)+"\n")
        except OSError:
            self.log_path = None

    def button(self, text, fn):
        button = tk.Button(self.frame, text=text, command=fn, bg="#e2eeea", fg=GREEN,
                           font=("Microsoft YaHei UI", -12), padx=8, pady=2, relief="flat", cursor="hand2")
        button.pack(side="right", padx=(5,0))
        return button

    def mode(self, selected=LOCAL):
        if self.app.busy or self.record is not None:
            self.app.note.set("请先结束当前任务或保存正在记录的步骤。")
            return
        self.selected = selected
        self.switch.configure(text=selected + " ▾")
        self.preview = None
        local = selected != DESKTOP
        self.app.privacy.set("本机推理 · 访问网站或搜索时浏览器会联网" if local
                             else "云端模式 · 非快捷任务会发屏幕与指令给 OpenCode Go")
        self.app.note.set("可试「组合 写一首关于西湖的诗，放到记事本」" if local else "已切换至 DeepSeek 桌面操作")
        if selected == HYBRID:
            self.app.privacy.set("简单任务留本机 · 调研只发送关键词和公开资料，不发截图")
            self.app.note.set("可试「百度搜索 OpenSkydive 开源插件，汇总成 Excel」")
        for button in [self.library, self.record_btn, self.perception.button]:
            button.configure(state="normal" if local else "disabled")

    def show_reports(self):
        if self.app.busy:
            return
        try:
            os.startfile(self.last_report.parent)
        except OSError:
            self.app.note.set("无法打开报告目录。")

    def choose(self):
        if self.app.busy:
            return
        try:
            saved,index = guides.catalog()
        except LocalError as e:
            self.app.note.set(str(e))
            return
        if not saved:
            self.app.note.set("点击「记录步骤」，执行任务后点「保存指南」，即可在这里选择。")
            return
        names = saved.keys()
        if len(saved)>20:
            query=simpledialog.askstring("我的指南","输入指南名称或关键词",parent=self.app.root)
            if not query:
                return
            names=index.search(query.strip())
            if not names:
                self.app.note.set("没有匹配的指南，可换关键词或点击「看屏」。")
                return
        menu = tk.Menu(self.frame, tearoff=0, font=("Microsoft YaHei UI",-13))
        for name in names:
            steps=saved[name]
            menu.add_command(label=f"{name}    ·    {len(steps)} 步", command=lambda n=name:self.fill(n))
        menu.tk_popup(self.library.winfo_rootx(), self.library.winfo_rooty()+self.library.winfo_height())

    def fill(self, name):
        self.app.clear()
        self.app.entry.insert(0, "运行指南 " + name)
        self.run(self.app.entry.get(), False)

    def toggle_record(self):
        if self.app.busy:
            return
        if self.record is None:
            self.record = []
            self.record_btn.configure(text="保存指南 · 0")
            self.app.note.set("仅记录在本机模式执行的操作，最多 6 步。再次点击可结束。")
            return
        if self.record:
            if not messagebox.askyesno("确认已完成的步骤",
                    guides.format_steps(self.record) + "\n\n请确认操作已达到预期。搜索词会随指南保存在本机。\n保存这些步骤吗？",
                    default="no", parent=self.app.root):
                if not messagebox.askyesno("结束记录","放弃这些步骤？选否继续记录。", parent=self.app.root, default="no"):
                    return
                self.app.note.set("已放弃本次记录")
            else:
                name = simpledialog.askstring("保存指南","给这组操作取个名字，例如「查资料」",parent=self.app.root)
                if not name:
                    return
                try:
                    guides.save_guide(name, self.record)
                except (OSError, LocalError) as exc:
                    self.app.note.set(str(exc)[:75])
                    return
                self.app.note.set(f"已保存，可以说「运行指南 {name}」")
        else:
            self.app.note.set("没有已执行的步骤，已结束记录")
        self.record = None
        self.record_btn.configure(text="记录步骤")

    def cancel(self, stopped=True):
        if self.composition_stop:
            self.composition_stop.set()
            self.composition_stop = None
        if stopped:
            self.preview = None
        if self.story_stop:
            self.story_stop.set()
            self.story_stop = None
        if self.research_stop:
            self.research_stop.set()
            self.research_stop = None
        self.perception.cancel()
        self.log("local.end", stopped=stopped)
        self.log_path = None
        self.serial += 1
        if self.pending:
            self.app.root.after_cancel(self.pending)
            self.pending = None
        self.app.busy = False
        self.app.entry.configure(state="normal")
        self.app.icon()

    def run(self, task, live):
        app = self.app
        if app.busy:
            return
        if task.startswith(("组合 ","协同组合 ","记录组合 ","回放组合 ")):
            from composition.panel import submit
            submit(self, task, live)
            return
        if pill_browser.wants_report(task):
            if self.selected != HYBRID:
                app.note.set("本机模式不会联网调研。请从左上角选择「端云协同」。")
                return
            if self.record is not None:
                app.note.set("调研不会录入指南，请先结束步骤记录。")
                return
            try:
                request = research.recognize(task)
            except LocalError as exc:
                app.note.set(str(exc))
                return
            if request:
                self.start_research(request, live)
                return
        self.serial += 1
        key = self.serial
        self.log("local.start", chars=len(task), mode="live" if live else "preview")
        app.busy = True
        app.layout(True)
        app.entry.configure(state="readonly")
        app.status.set("本机规划中…")
        if notepad_story.recognize(task):
            app.status.set("本机 4B 正在写故事…")
        app.note.set("首次加载模型可能需要几十秒。点红色按钮可取消。")

        def prepare():
            try:
                source, steps = guides.plan(task)
                self.events.put((key, task, live, source, steps, None))
            except LocalError as exc:
                self.events.put((key, task, live, "", (), str(exc)))
            except Exception as exc:
                self.events.put((key, task, live, "", (), "本地服务异常 " + type(exc).__name__ + "，请检查 server.log。"))
        if self.preview and self.preview[0] == task:
            _, source, steps = self.preview
            self.events.put((key, task, live, source, steps, None))
        else:
            threading.Thread(target=prepare,daemon=True).start()

    def start_research(self, request, live):
        app = self.app
        if not live:
            app.note.set("仅预览，未联网。点击「执行」开始调研。")
            messagebox.showinfo("端云协同 · 预览", request.preview(), parent=app.root)
            return
        if not messagebox.askyesno("端云协同 · 调研", request.preview() + "\n\n执行并在本机保存新文件吗？",
                                   default="no", parent=app.root):
            app.note.set("已取消，未联网")
            return
        self.serial += 1
        key = self.serial
        stopped = self.research_stop = threading.Event()
        self.preview = None
        self.log("local.start", mode="research")
        app.busy = True
        app.layout(True)
        app.entry.configure(state="readonly")
        app.status.set("端云协同 · 正在启动")
        app.note.set("读取公开资料，点红色按钮可停止。")

        def report(stage, **meta):
            self.events.put((key, None, True, stage, meta, None))

        def work():
            try:
                from research.runner import run
                path, matched, rows = run(request, stopped, report)
                report("done", path=path, matched=matched, rows=rows)
            except LocalError as exc:
                self.events.put((key, None, True, "failed", {}, str(exc)))
            except Exception as exc:
                self.events.put((key, None, True, "failed", {}, "调研出错 · " + type(exc).__name__))
        threading.Thread(target=work, daemon=True).start()

    def remember_report(self, path):
        self.last_report = path
        self.reports_btn.pack(side="right", padx=(5, 0))

    def research_event(self, stage, meta, error):
        self.log("research." + stage, **{k: v for k, v in meta.items() if k != "path"})
        if error:
            self.finish(error)
        elif stage == "done":
            self.remember_report(meta["path"])
            source = "百度与 GitHub" if meta["matched"] else "仅 GitHub，未读到百度页"
            self.finish(f"已生成 Excel · {meta['rows']} 条 · {source}。点「报告」查看。")
        else:
            label = {
                "search": "百度搜索与云端规划",
                "verify": "核对公开仓库",
                "summarize": "DeepSeek 整理资料",
                "export": "写入并校验 Excel",
            }.get(stage)
            if label:
                self.app.status.set("端云协同 · " + label)

    def finish(self, message):
        self.pending = None
        self.cancel(stopped=False)
        self.app.status.set("Control computer")
        self.app.note.set(message)

    def offer_story(self, key, draft, live):
        app = self.app
        if self.record is not None:
            self.finish("请先结束指南录制，故事正文不会保存到指南。")
            return
        if not live:
            messagebox.showinfo("预览 · 本机小故事", draft.preview(), parent=app.root)
            if key == self.serial:
                self.finish("已预览，未打开记事本。点击「执行」使用同一篇故事。")
            return
        if not messagebox.askyesno("确认本机写作", draft.preview()+"\n\n现在打开新页并写入吗？",
                                   parent=app.root, default="no"):
            if key == self.serial:
                self.finish("已取消，未打开记事本")
            return
        if key != self.serial:
            return
        self.preview = None
        stop = self.story_stop = threading.Event()
        app.status.set("正在打开记事本并核验…")
        app.note.set("请保持新记事本在前台，暂时不要输入或切换标签。")

        def work():
            try:
                result = notepad_story.launch(draft, stop)
                self.events.put((key, None, True, "story", result, None))
            except Exception as exc:
                self.events.put((key, None, True, "story", None, "请核对记事本 · "+type(exc).__name__))
        threading.Thread(target=work, daemon=True).start()

    def poll(self):
        self.perception.poll()
        while not self.events.empty():
            key, task, live, source, steps, error = self.events.get()
            if key != self.serial:
                # A stopped run may have published just before the UI invalidated
                # its serial. Recover only that receipt, never complete another run.
                if (
                    task is None
                    and key + 1 == self.serial
                    and not self.app.busy
                    and source == "done"
                    and not error
                    and steps["path"].is_file()
                ):
                    self.remember_report(steps["path"])
                    self.app.note.set("停止前已生成 Excel，点「报告」查看。")
                continue
            if source == "composition":
                if error:
                    self.finish(error)
                else:
                    from composition.panel import show
                    show(self, key, task, live, steps)
                continue
            if source == "composition_result":
                self.finish(steps)
                continue
            if task is None:
                if source == "story":
                    if error:
                        self.finish(error)
                        continue
                    self.log("story.result", status=steps.status, route=steps.route)
                    self.finish("已写入记事本，全文核验一致。可按 Ctrl+S 保存。" if steps.status=="verified"
                                else steps.message)
                    continue
                self.research_event(source, steps, error)
                continue
            if error:
                self.log("plan.unavailable")
                self.finish(error[:50]+" · 也可点击「看屏」手动操作")
                continue
            self.log("plan.ready", source=source.split(" · ")[0], count=len(steps))
            self.preview = task, source, steps
            if len(steps)==1 and isinstance(steps[0], notepad_story.Draft):
                self.offer_story(key, steps[0], live)
                continue
            summary = " → ".join(step.label() for step in steps)
            if not live:
                self.finish(f"{source} · {summary}"[:72])
                if len(summary) > 53 or len(steps)>3:
                    messagebox.showinfo("预览 · "+source, guides.format_steps(steps), parent=self.app.root)
                continue
            if self.record is not None and len(self.record) + len(steps) > guides.MAX_STEPS:
                self.finish("超出 6 步，请先保存本次指南。")
                continue
            if self.record and steps[0].action == guides.WAIT:
                self.finish("等待 Codex 只能作为已记录指南的第一步。")
                continue
            quick = (source == "本机快捷" and len(steps)==1 and self.app.quick.get()
                     and pill_browser.remaining() and pill_browser.destination(task) == steps[0].url())
            if not quick and not messagebox.askyesno("确认本机操作 · "+source,
                    guides.format_steps(steps) + "\n\n执行以上步骤吗？", parent=self.app.root, default="no"):
                self.log("plan.declined")
                self.finish("已取消，未执行")
                continue
            if key == self.serial:
                self.preview = None
                self.perform(key, steps, 0)

    def perform(self, key, steps, i):
        self.pending = None
        if key != self.serial:
            return
        step = steps[i]
        if step.action == guides.WAIT:
            self.perception.start(follow=(key,steps))
            return
        self.app.status.set(f"本机执行中 · {i+1}/{len(steps)}")
        self.app.note.set(step.label()[:68])
        try:
            step.launch()
        except OSError as exc:
            self.log("dispatch.failed", index=i+1, winerror=getattr(exc,"winerror",None))
            self.finish(f"第 {i+1} 步未能启动，后续已取消。Windows 错误 {getattr(exc,'winerror',None)}")
            return
        self.log("dispatch.submitted", index=i+1, kind="app" if step.action in guides.APPS else "web")
        if self.record is not None:
            self.record.append(step)
            self.record_btn.configure(text=f"保存指南 · {len(self.record)}")
        if i+1 < len(steps):
            self.pending = self.app.root.after(950, lambda:self.perform(key,steps,i+1))
        else:
            count = len(steps) - int(steps[0].action == guides.WAIT)
            self.finish(f"已向系统提交 {count} 步，请确认应用或网页是否打开。")
