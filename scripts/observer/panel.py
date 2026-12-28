"""Tk binding. Nothing is initialized or recorded upon normal pill startup."""

import os
import time
import tkinter as tk
from tkinter import messagebox

from .samples import NAMES
from .service import Observer
from .state import LABELS, BLOCKED


class Perception:
    def __init__(self, panel):
        self.local = panel
        self.app = panel.app
        self.button = panel.button("感知 ▾", self.menu)
        self.active = None
        self.follow = None
        self.last = None

    def menu(self):
        if self.app.busy or self.app.listening:
            return
        m = tk.Menu(self.button, tearoff=0, font=("Microsoft YaHei UI", -13))
        m.add_command(label="观察 Codex 状态（不保存）", command=lambda: self.observe(False))
        m.add_command(label="采集 Codex 图标和状态…", command=lambda: self.observe(True))
        m.add_command(label="复核样本与本机学习…", command=self.review)
        m.add_separator()
        m.add_command(label="插入「等待 Codex 空闲」", command=self.insert)
        m.tk_popup(self.button.winfo_rootx(), self.button.winfo_rooty() + self.button.winfo_height())

    def insert(self):
        if self.app.busy:
            return
        self.app.entry.insert(0, "等待 Codex 空闲后" if self.app.entry.get().strip() else "等待 Codex 空闲")
        self.app.note.set("先点一下 Codex。只有观察到运行后稳定空闲才会继续。")

    def review(self):
        if self.app.busy:
            return
        try:
            from .review import Review

            Review(self.app.root)
        except Exception as exc:
            self.app.note.set("样本库打开失败 · " + type(exc).__name__)

    def observe(self, learn):
        if self.app.busy or self.app.listening or self.button["state"]=="disabled":
            return
        notice = (
            "仅在本次观察中，将可见的标题栏按钮、发送、语音或停止按钮小图和状态变化存到本机。"
            "最多保存 1500 张，可在「复核样本」删除。未复核的样本不用于学习。"
            if learn
            else "只在内存里分析标题栏、发送、语音或停止按钮小图和按钮状态，不保存样本。"
        )
        if not messagebox.askyesno(
            "观察 Codex",
            notice + "\n\n最长 30 分钟。切换窗口会结束，点击药丸红点可停止。\n确认后请保持目标 Codex 会话在前台。",
            default="no",
            parent=self.app.root,
        ):
            return
        self.local.serial += 1
        self.app.busy = True
        self.app.entry.configure(state="readonly")
        self.start(learn=learn)

    def start(self, learn=False, follow=None):
        from pill_focus import api, owner
        from .windows import is_codex

        target = self.app.target
        try:
            ok = target and is_codex(*target)
        except Exception:
            ok = False
        if not ok:
            self.local.finish("请先点目标 Codex 会话，再点药丸。没有启动感知。")
            return
        self.follow = follow
        self.last = None
        self.app.layout(False)
        self.app.status.set("请切回 Codex…")
        self.app.root.update_idletasks()
        self.active = observer = Observer(target, learn=learn, waiting=follow is not None).start()

        def restore():
            # Let Tk finish mapping the collapsed pill and dismissing its modal dialog.
            # Never take focus back from another application.
            if (
                self.active is observer
                and owner(api.GetForegroundWindow()) == os.getpid()
                and owner(target[0]) == target[1]
            ):
                api.SetForegroundWindow(target[0])

        self.app.root.after(120, restore)

    def cancel(self):
        if self.active:
            self.active.stop.set()
        self.active = None
        self.follow = None
        self.last = None

    def end(self, text):
        self.local.finish(text)
        self.app.status.set(text[:16])

    def poll(self):
        obs = self.active
        if not obs:
            return
        row = obs.read()
        if row is None or self.last == row:
            return
        self.last = row
        state = row.state
        prefix = "等待" if obs.waiting else ("采集" if obs.learn else "观察")
        status = "尚未看到运行" if obs.waiting and state == "idle" else LABELS[state]
        self.app.status.set(prefix + " · " + status[:11])
        detail = "  ".join(f"{NAMES[a]}→{NAMES[b]}" for a, b, _, _ in row.icons)
        self.app.note.set(f"{row.ms} ms · 新增 {row.saved} 张  {detail}"[:70])
        if state in ("timeout", "changed", "stale", "failed") or (obs.waiting and state in BLOCKED):
            self.end((row.reason or LABELS[state]) + ("，后续未执行" if obs.waiting else f" · 新增 {row.saved} 张"))
            return
        if state != "returned" or not obs.waiting:
            return
        from pill_focus import api, owner

        key, steps = self.follow
        self.cancel()
        if (
            key != self.local.serial
            or time.monotonic() - row.at > 0.8
            or api.GetForegroundWindow() != obs.target[0]
            or owner(obs.target[0]) != obs.target[1]
        ):
            self.end("状态过期或窗口变化，后续未执行")
            return
        self.local.log("wait.idle", ms=row.ms)
        if self.local.record is not None:
            self.local.record.append(steps[0])
            self.local.record_btn.configure(text=f"保存指南 · {len(self.local.record)}")
        if len(steps) > 1:
            self.local.perform(key, steps, 1)
        else:
            self.end("Codex 已回到空闲，请核验结果")
