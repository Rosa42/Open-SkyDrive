"""User-reviewed, reversible learning from local crops."""

import io
from queue import Queue
import threading
import tkinter as tk
from tkinter import ttk, messagebox
from PIL import Image, ImageTk

from .samples import Store, CLASSES, ZH, NAMES
from .state import LABELS


class Review:
    def __init__(self, parent, directory=None):
        self.store = Store(directory)
        self.win = w = tk.Toplevel(parent)
        w.title("Freefall · 本机图标学习")
        w.attributes("-topmost", True)
        w.resizable(False, False)
        w.protocol("WM_DELETE_WINDOW", self.close)
        body = ttk.Frame(w, padding=16)
        body.pack()
        self.total = ttk.Label(body, font=("Microsoft YaHei UI", 11, "bold"))
        self.total.pack(anchor="w")
        self.thumb = ttk.Label(body)
        self.thumb.pack(pady=(10, 4))
        self.info = ttk.Label(body)
        self.info.pack()
        row = ttk.Frame(body)
        row.pack(pady=10)
        self.choice = ttk.Combobox(row, state="readonly", width=16, values=ZH)
        self.choice.pack(side="left")
        self.accept = ttk.Button(row, text="确认标签", command=lambda: self.mark(True))
        self.accept.pack(side="left", padx=6)
        self.reject = ttk.Button(row, text="丢弃小图", command=lambda: self.mark(False))
        self.reject.pack(side="left")
        self.history = ttk.Label(body, wraplength=406)
        self.history.pack(fill="x", pady=5)
        ttk.Separator(body).pack(fill="x", pady=7)
        self.model = ttk.Label(body)
        self.model.pack(anchor="w")
        self.tip = ttk.Label(body, text="从已确认的样本学习，启用后在下次观察时生效。", wraplength=408)
        self.tip.pack(fill="x", pady=6)
        bar = ttk.Frame(body)
        bar.pack()
        self.train_btn = ttk.Button(bar, text="训练候选", command=self.train)
        self.deploy = ttk.Button(bar, text="启用候选", command=lambda: self.activate(self.candidate))
        self.reset = ttk.Button(bar, text="恢复基础版", command=lambda: self.activate(None))
        self.clear_btn = ttk.Button(bar, text="清空数据", command=self.clear)
        for btn in (self.train_btn, self.deploy, self.reset, self.clear_btn):
            btn.pack(side="left", padx=3)
        self.training = False
        self.refresh()
        w.grab_set()

    def refresh(self):
        s = self.store
        total, n = s.counts()
        self.total.configure(text=f"待复核 {total - n}    已确认 {n}    本机上限 1500 张")
        item = s.pending()
        self.ident = None
        if item:
            self.ident, source, hint, pred, score, png = item
            with Image.open(io.BytesIO(png)) as img:
                img = img.convert("RGB")
                img.thumbnail((96, 96))
                img = img.resize((img.width * 2, img.height * 2), Image.Resampling.NEAREST)
                self.photo = ImageTk.PhotoImage(img, master=self.win)
            self.thumb.configure(image=self.photo)
            self.info.configure(
                text=("标题栏" if source == "caption" else "输入区按钮")
                + f"    UIA 建议 {NAMES[hint]}    视觉 {NAMES[pred]} · {score:.2f}"
            )
            self.choice.current(CLASSES.index(hint))
        else:
            self.thumb.configure(image="")
            self.info.configure(text="暂无待复核样本")
        for btn in (self.accept, self.reject):
            btn.configure(state="normal" if item else "disabled")
        self.choice.configure(state="readonly" if item else "disabled")
        edges = s.db.execute("SELECT after_state FROM edges ORDER BY id DESC LIMIT 5").fetchall()
        self.history.configure(text="最近状态    " + (" → ".join(LABELS[k] for (k,) in reversed(edges)) or "暂无"))
        versions = s.db.execute("SELECT version,active,n FROM heads ORDER BY rowid DESC").fetchall()
        active = next((v[:6] for v, flag, count in versions if flag), "基础版")
        self.candidate = versions[0][0] if versions and not versions[0][1] else None
        pending = f"    候选 {self.candidate[:6]} · {versions[0][2]} 张" if self.candidate else ""
        self.model.configure(text="使用中    " + active + pending)
        for btn in (self.train_btn, self.reset, self.clear_btn):
            btn.configure(state="normal")
        self.deploy.configure(state="normal" if self.candidate else "disabled")

    def mark(self, keep):
        if self.ident is not None and not self.training:
            self.store.review(self.ident, CLASSES[self.choice.current()] if keep else None)
            self.refresh()

    def train(self):
        if self.training:
            return
        self.training = True
        for btn in (self.accept, self.reject, self.train_btn, self.deploy, self.reset, self.clear_btn):
            btn.configure(state="disabled")
        self.tip.configure(text="正在本机提取特征，关闭窗口前请等待训练结束…")
        result = Queue()
        path = self.store.path

        def worker():
            from contextlib import closing

            try:
                from .vision import Model

                with closing(Store(path)) as s:
                    _, n = s.train(Model())
                result.put(f"已使用 {n} 张样本。候选只辅助识别，需手动启用。")
            except ValueError:
                result.put("至少确认两类图标，并检查基础模型是否完整。")
            except Exception as exc:
                result.put("训练失败 · " + type(exc).__name__)

        def poll():
            if result.empty():
                self.win.after(100, poll)
                return
            self.training = False
            self.tip.configure(text=result.get())
            self.refresh()

        threading.Thread(target=worker, daemon=True).start()
        self.win.after(100, poll)

    def activate(self, version):
        self.store.activate(version)
        self.refresh()
        self.tip.configure(text="已更新。下次观察时生效。")

    def clear(self):
        if messagebox.askyesno(
            "清空学习数据",
            "删除此电脑上感知模块的小图、状态轨迹和本地候选？指南不受影响。",
            default="no",
            parent=self.win,
        ):
            self.store.clear()
            self.refresh()
            self.tip.configure(text="已清空并恢复基础模型。")

    def close(self):
        if not self.training:
            self.store.close()
            self.win.destroy()
