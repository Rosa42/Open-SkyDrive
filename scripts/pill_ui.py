"""Windows resident control pill. No microphone or screen access at startup."""
import ctypes
import os
from pathlib import Path
import subprocess
import threading
import tkinter as tk
from tkinter import messagebox
from queue import Queue
from PIL import Image, ImageDraw, ImageTk
import pill_browser
from pill_voice import Voice
from pill_local_ui import DESKTOP, HYBRID, LocalPanel
from pill_focus import api, external, owner, STOP

BASE = Path(__file__).resolve().parents[1]
os.chdir(BASE)
user = ctypes.windll.user32
user.SetProcessDPIAware()
BG = "#f8f8f8"
INK = "#373839"
GREEN = "#087e63"


class Pill:
    def __init__(self, root):
        self.root = root
        self.voice = Voice()
        self.listening = self.busy = self.open = False
        self.proc = None
        self.screen = None
        self.pending = None
        self.results = Queue()
        self.partial = ""
        self.status = tk.StringVar(value="Control computer")
        self.note = tk.StringVar(value="本地语音识别  ·  点击右侧麦克风开始")
        root.title("Freefall · Control computer")
        root.overrideredirect(True)
        root.attributes("-topmost", True)
        root.attributes("-transparentcolor", "#ff00ff")
        root.configure(bg="#ff00ff")
        self.canvas = tk.Canvas(root, highlightthickness=0, bg="#ff00ff")
        self.canvas.pack(fill="both", expand=True)
        self.label = tk.Label(root, textvariable=self.status, bg=BG, fg=INK,
                              font=("Segoe UI", -14), anchor="w", cursor="hand2")
        self.label.bind("<Button-1>", lambda _: self.layout(not self.open))
        self.mic = tk.Label(root, bg=BG, cursor="hand2", bd=0)
        self.mic.bind("<Button-1>", self.toggle)
        self.canvas.bind("<Button-1>", lambda _: self.layout(not self.open))
        self.panel = tk.Frame(root, bg=BG)
        self.local_panel = LocalPanel(self)
        self.privacy = tk.StringVar()
        self.entry = tk.Entry(self.panel, font=("Microsoft YaHei UI", -15), relief="flat",
                              fg=INK, insertbackground=GREEN, highlightthickness=1,
                              highlightbackground="#dedede", highlightcolor=GREEN)
        self.entry.pack(fill="x", ipady=6)
        self.entry.bind("<Return>", lambda _: self.run(False))
        tk.Label(self.panel, textvariable=self.note, bg=BG, fg="#55595a",
                 font=("Microsoft YaHei UI", -12), wraplength=380, anchor="w",
                 justify="left").pack(fill="x", pady=(6,3))
        self.quick = tk.BooleanVar(value=bool(pill_browser.remaining()))
        tk.Checkbutton(self.panel, text="浏览器打开与搜索免确认（60 分钟）", variable=self.quick,
                       command=self.toggle_quick, bg=BG, fg=GREEN, font=("Microsoft YaHei UI", -12),
                       anchor="w").pack(fill="x")
        tk.Label(self.panel, textvariable=self.privacy,
                 font=("Microsoft YaHei UI", -12), bg=BG, fg="#676b6f", anchor="w").pack(fill="x")
        self.local_panel.mode()
        row = tk.Frame(self.panel, bg=BG)
        row.pack(fill="x", pady=9)
        for name, fn in [("预览", lambda:self.run(False)), ("执行", lambda:self.run(True)),
                         ("看屏", self.look), ("停止", self.stop), ("清空", self.clear), ("退出", self.quit)]:
            tk.Button(row, text=name, command=fn, font=("Microsoft YaHei UI", -13),
                      bg=GREEN if name=="预览" else "#eaecec", fg="white" if name=="预览" else INK,
                      relief="flat", cursor="hand2", padx=9, pady=3).pack(side="left", padx=(0,6))
        root.bind("<Escape>", lambda _: self.stop())
        root.bind("<Button-3>", lambda _: self.layout(not self.open))
        root.protocol("WM_DELETE_WINDOW", self.quit)
        self.layout(False)
        self.target = None
        self.poll()

    def layout(self, expand):
        self.open = expand
        w,h = (438,298) if expand else (244,40)
        self.root.geometry(f"{w}x{h}+{(self.root.winfo_screenwidth()-w)//2}+16")
        c = self.canvas
        c.delete("all")
        im = Image.new("RGB", (4*w,4*h), "#ff00ff")
        d = ImageDraw.Draw(im)
        d.rounded_rectangle((4,4,w*4-5,h*4-5), 76, fill=BG, outline="#d9dadd", width=4)
        im = im.resize((w,h),Image.Resampling.LANCZOS)
        # Keep antialiased edges neutral on the Windows colour key.
        for x in range(w):
            for y in range(h):
                r,g,b = im.getpixel((x,y))
                if r-g>5:
                    im.putpixel((x,y), (255,0,255) if g<120 else (220,220,220))
        self.bg = ImageTk.PhotoImage(im)
        c.create_image(0,0,image=self.bg,anchor="nw")
        self.label.place(x=16,y=7,width=w-60,height=26)
        self.mic.place(x=w-39,y=6,width=28,height=28)
        self.icon()
        if expand:
            self.panel.place(x=17,y=43,width=w-34,height=248)
            self.entry.focus_set()
        else:
            self.panel.place_forget()

    def icon(self):
        im = Image.new("RGB",(96,96),BG)
        d = ImageDraw.Draw(im)
        if self.listening or self.busy:
            d.ellipse((4,4,92,92), fill=GREEN if self.listening else "#c64b38")
            d.rounded_rectangle((32,32,64,64),6,fill="white")
        else:
            d.rounded_rectangle((35,15,61,55),13,outline="#535557",width=5)
            d.arc((23,20,73,68),0,180,fill="#535557",width=5)
            d.line((48,66,48,80),fill=INK,width=5)
            d.line((37,80,59,80),fill=INK,width=5)
        self.pic=ImageTk.PhotoImage(im.resize((22,22), Image.Resampling.LANCZOS))
        self.mic.configure(image=self.pic)

    def toggle(self, event=None):
        if self.listening or self.busy:
            self.stop()
            return
        self.layout(True)
        if self.voice.start():
            self.listening=True
            self.status.set("正在启动本地识别…")
            self.note.set("语音仅在本机转写，点击绿色按钮结束录音")
            self.icon()

    def clear(self):
        if self.busy:
            return
        self.local_panel.preview = None
        self.entry.delete(0,"end")
        self.partial=""

    def stop(self):
        if self.screen is not None:
            self.screen.close()
            return
        if self.local_panel.selected != DESKTOP and self.busy:
            self.local_panel.cancel()
        self.voice.stop.set()
        if self.listening and self.partial:
            self.entry.insert("end",self.partial)
        self.listening=False
        self.partial=""
        if self.pending is not None:
            self.root.after_cancel(self.pending)
            self.pending=None
            self.busy=False
        if self.proc and self.proc.poll() is None:
            self.proc.terminate()
        self.status.set("Control computer")
        self.note.set("已停止  ·  可修改指令或重新录音")
        self.icon()

    def quit(self):
        self.stop()
        if self.screen is not None:
            return
        self.root.destroy()

    def look(self, label="", *, job="", live=False):
        if self.screen is not None:
            self.screen.dialog.lift()
            return
        if self.busy:
            self.note.set("请先停止当前任务，再打开本机看屏。")
            return
        self.stop()
        try:
            from screen_control.core import Refused
            from pill_screen import ScreenPanel
            self.screen = ScreenPanel(self,label,job=job,live=live)
        except ImportError as exc:
            self.note.set("缺少本机看屏依赖 · "+str(exc.name))
        except Refused as exc:
            self.note.set(str(exc))
        except Exception as exc:
            self.note.set("看屏初始化失败，请重新选择窗口 · "+type(exc).__name__)

    def toggle_quick(self):
        try:
            pill_browser.enable(self.quick.get())
        except OSError:
            self.quick.set(False)
            self.note.set("无法保存免确认设置，请检查目录权限")

    def run(self, live):
        if self.busy:
            return
        self.stop()
        task=self.entry.get().strip()
        if task == "审核组合" or task.startswith("组合技能"):
            from composition.panel import manage, Refused
            try:
                manage(self.local_panel,task,live)
            except Refused as exc:
                self.note.set(str(exc))
            except Exception as exc:
                self.note.set("组合技能读取失败 · "+type(exc).__name__)
            return
        if task in ("记录组合","回放组合"):
            self.note.set("请使用「记录组合 新任务」或「回放组合 技能名 新任务」。")
            return
        if task == "恢复组合":
            from composition.panel import recovery_dialog,Refused
            try:
                recovery_dialog(self.local_panel,live=live)
            except Refused as exc:
                self.note.set(str(exc))
            except Exception as exc:
                self.note.set("请核对待恢复任务 · "+type(exc).__name__)
            return
        if task.startswith("协同组合 ") and self.local_panel.selected != HYBRID:
            self.note.set("请先切换到「端云协同」，或使用「组合 」在本机规划。")
            return
        if task.startswith(("组合 ","协同组合 ","记录组合 ","回放组合 ")):
            if self.local_panel.selected == DESKTOP:
                self.note.set("组合指令仅在本机处理，请切换至「本机 Qwen 4B」。")
                return
            self.local_panel.run(task,live)
            return
        if task.startswith(("运行技能", "匹配技能","规划 ","流程 ","协同 ")):
            self.look(job=task,live=live)
            return
        if task and self.target and self.local_panel.selected != DESKTOP:
            from local_llama import DATA
            if (DATA/"desktop-skills.db").is_file():
                from screen_control.skills import exact_alias
                if exact_alias(DATA/"desktop-skills.db",self.target,task):
                    self.look(job="运行技能 "+task,live=live)
                    return
        if task.startswith(("自主操作", "自主 ")):
            self.look(job=task.removeprefix("自主操作").removeprefix("自主").strip(" ：:"),live=live)
            return
        if task in ("看屏","屏幕操作","实时看屏") or task.startswith("看屏 "):
            self.look(task[2:].strip() if task.startswith("看屏 ") else "")
            return
        if not task:
            self.note.set("请先输入指令或点击麦克风")
            return
        if self.local_panel.selected != DESKTOP:
            self.local_panel.run(task, live)
            return
        local = bool(pill_browser.destination(task))
        quick = live and local and self.quick.get() and bool(pill_browser.remaining())
        if not local and not os.getenv("OPENCODE_API_KEY","").strip():
            self.note.set("未找到 OPENCODE_API_KEY，仍可点击「看屏」在本机操作")
            return
        target = self.target
        if live and not local and (not target or not external(target[0]) or owner(target[0]) != target[1]):
            self.note.set(STOP)
            return
        self.busy=True
        if live and not quick and not messagebox.askyesno("Freefall · 实际执行",
                f"允许 Freefall 操作鼠标和键盘？连按两次 Esc 可停止。\n\n{task}",
                default="no", parent=self.root):
            self.busy=False
            return
        self.expected = target[0] if live and not local else 0
        self.status.set("正在执行 · Esc × 2" if live else "正在预览…")
        self.layout(False)
        self.root.update_idletasks()
        if self.expected:
            api.SetForegroundWindow(self.expected)
        self.pending=self.root.after(650, lambda:self.launch(task,live,quick))

    def launch(self, task, live, quick=False):
        self.pending=None
        if self.expected and (api.GetForegroundWindow() != self.expected or
                     not external(self.expected) or owner(self.expected) != self.target[1]):
            self.results.put(STOP)
            return
        env=dict(os.environ, FREEFALL_PILL_PID=str(os.getpid()),
                 FREEFALL_PILL_TARGET=str(self.expected), PYTHONPATH=str(BASE/"src"), PYTHONUTF8="1")
        try:
            self.proc=subprocess.Popen([str(BASE/".venv/Scripts/python.exe"),"scripts/pill_task.py",
                "quick" if quick else "live" if live else "preview"], stdin=subprocess.PIPE,stdout=subprocess.PIPE,
                stderr=subprocess.STDOUT, text=True, encoding="utf8", errors="replace",
                creationflags=subprocess.CREATE_NO_WINDOW, env=env)
        except OSError as e:
            self.results.put(str(e))
            return
        def collect():
            output=self.proc.communicate(task)[0]
            lines=output.splitlines()
            steps=[s.split("cmd ",1)[1] for s in lines if "] cmd " in s]
            end=next((s.partition("result: ")[2] for s in reversed(lines) if "result: " in s),"")
            if self.proc.returncode:
                end=end or next((s for s in reversed(lines) if s.strip()),"已停止")
            elif not live:
                end="仅预览 · "+" / ".join(steps) if steps else "仅预览 · "+end
            self.results.put(STOP if STOP in output else end or "任务结束")
        threading.Thread(target=collect,daemon=True).start()

    def poll(self):
        self.local_panel.poll()
        if self.quick.get() and not pill_browser.remaining():
            self.quick.set(False)
        fg=api.GetForegroundWindow()
        if not self.busy and external(fg):
            self.target=(fg,owner(fg))
        while not self.voice.events.empty():
            kind,text=self.voice.events.get()
            if not self.listening:
                continue
            if kind=="error":
                self.stop()
                self.note.set("无法使用麦克风或语音模型，请检查设备。"+text[:65])
                self.layout(True)
            elif kind=="final":
                self.partial=""
                self.entry.insert("end",text)
                self.entry.xview_moveto(1)
                self.status.set("正在聆听…")
            else:
                self.partial=text
                self.status.set(text[-24:] or "正在聆听…")
        if not self.results.empty():
            text=self.results.get()
            self.busy=False
            self.proc=None
            self.status.set("Control computer")
            self.note.set(text[:78])
            self.layout(True)
        self.root.after(60,self.poll)
