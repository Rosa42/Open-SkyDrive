"""Windows desktop-local Freefall launcher, also usable under pythonw."""
import ctypes as c
from ctypes import wintypes as w
import hashlib
import logging
from pathlib import Path
import sys

LOG = Path(__file__).resolve().parents[1] / "Freefall-Pill.log"
kernel = c.WinDLL("kernel32", use_last_error=True)
user = c.WinDLL("user32", use_last_error=True)
kernel.CreateMutexW.restype = kernel.CreateEventW.restype = w.HANDLE
kernel.CreateMutexW.argtypes = [w.LPVOID, w.BOOL, w.LPCWSTR]
kernel.CreateEventW.argtypes = [w.LPVOID, w.BOOL, w.BOOL, w.LPCWSTR]
user.GetThreadDesktop.restype = user.GetProcessWindowStation.restype = w.HANDLE
user.GetUserObjectInformationW.argtypes = [w.HANDLE, c.c_int, w.LPVOID, w.DWORD, w.LPDWORD]
for fn in (kernel.SetEvent, kernel.ResetEvent, kernel.CloseHandle):
    fn.argtypes = [w.HANDLE]
kernel.WaitForSingleObject.argtypes = [w.HANDLE, w.DWORD]
kernel.WaitForSingleObject.restype = w.DWORD


def object_name(handle):
    buf = c.create_unicode_buffer(512)
    if not user.GetUserObjectInformationW(handle, 2, buf, c.sizeof(buf), None):
        raise c.WinError(c.get_last_error())
    return buf.value


def report(message):
    logging.error(message)
    if sys.stderr:
        print(message, file=sys.stderr)
    user.MessageBoxW(None, f"{message}\n\n日志位置：{LOG}", "Freefall", 0x40010)


def start(handles):
    desktop = object_name(user.GetThreadDesktop(kernel.GetCurrentThreadId()))
    station = object_name(user.GetProcessWindowStation())
    logging.info("start station=%s desktop=%s", station, desktop)
    scope = hashlib.sha256(f"{station}/{desktop}".casefold().encode()).hexdigest()[:24]
    name = "Local\\FreefallOpenGoPill." + scope

    def keep(handle):
        if not handle:
            raise c.WinError(c.get_last_error())
        handles.append(handle)
        return handle

    # Create both signals before electing a primary, including concurrent starts.
    wake = keep(kernel.CreateEventW(None, False, False, name + ".wake"))
    ack = keep(kernel.CreateEventW(None, True, False, name + ".shown"))
    c.set_last_error(0)
    mutex = kernel.CreateMutexW(None, False, name)
    existed = c.get_last_error() == 183
    keep(mutex)
    if existed:
        if not kernel.ResetEvent(ack) or not kernel.SetEvent(wake):
            raise c.WinError(c.get_last_error())
        if kernel.WaitForSingleObject(ack, 5000) != 0:
            report("当前桌面已有 Freefall 实例，但窗口未响应。请检查原窗口。")
            return 1
        logging.info("existing window acknowledged")
        return 0

    from pill_ui import Pill, tk
    root = tk.Tk()

    def callback_error(*exc):
        logging.error("Tk callback", exc_info=exc)
        report("Freefall 窗口发生错误。")

    root.report_callback_exception = callback_error
    app = Pill(root)

    def show(expanded):
        root.withdraw()
        app.layout(expanded)
        root.update_idletasks()
        root.deiconify()
        root.attributes("-topmost", True)
        root.lift()
        root.update_idletasks()
        if expanded:
            app.entry.focus_force()
        logging.info("visible=%s expanded=%s geometry=%s",
                     root.winfo_viewable(), expanded, root.winfo_geometry())

    def poll():
        result = kernel.WaitForSingleObject(wake, 0)
        if result == 0:
            show(True)
            if root.winfo_viewable():
                kernel.SetEvent(ack)
        elif result != 258:
            raise c.WinError(c.get_last_error())
        root.after(125, poll)

    show(False)
    root.after(125, poll)
    root.mainloop()
    logging.info("closed")
    return 0


def main():
    handles = []
    try:
        logging.basicConfig(filename=LOG, encoding="utf-8", level=logging.INFO,
                            format="%(asctime)s %(process)d %(levelname)s %(message)s")
        return start(handles)
    except Exception as exc:
        logging.exception("startup failed")
        report(f"Freefall 启动失败：{exc}")
        return 1
    finally:
        for handle in reversed(handles):
            kernel.CloseHandle(handle)


if __name__ == "__main__":
    sys.exit(main())
