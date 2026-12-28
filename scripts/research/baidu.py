"""A read-only hint from the just-opened Baidu search. Never send raw UI text."""

import re
import time
from urllib.parse import parse_qs, urlsplit


def matches(url, query):
    try:
        parsed = urlsplit(url)
        return (
            parsed.scheme == "https"
            and parsed.netloc == "www.baidu.com"
            and parsed.path == "/s"
            and parse_qs(parsed.query).get("wd") == [query]
        )
    except (ValueError, AttributeError):
        return False


def normalize(text):
    return re.sub("[^a-z0-9]", "", text.lower())


def mentions(text, project):
    names = re.findall(r"\bgithub\.com/([\w-]{1,39}/[\w.-]{1,100})", text, re.I | re.ASCII)
    return {name.rstrip(".") for name in names if normalize(project) in normalize(name.split("/")[1])}


def read(request, stopped):
    """Return (matched document, public repo hints). Bound the wait and fail closed."""
    import comtypes
    import comtypes.client as client
    import win32gui

    comtypes.CoInitialize()
    try:
        ui = client.GetModule("UIAutomationCore.dll")
        automation = client.CreateObject(ui.CUIAutomation, interface=ui.IUIAutomation)
        doc_type = automation.CreatePropertyCondition(ui.UIA_ControlTypePropertyId, ui.UIA_DocumentControlTypeId)
        deadline = time.monotonic() + 7
        found = False
        while time.monotonic() < deadline and not stopped.wait(0.35):
            hwnd = win32gui.GetForegroundWindow()
            title = win32gui.GetWindowText(hwnd)
            if not title.startswith(request.query) or "百度搜索" not in title:
                continue
            root = automation.ElementFromHandle(hwnd)
            doc = root.FindFirst(ui.TreeScope_Descendants, doc_type)
            if not doc or not matches(doc.GetCurrentPropertyValue(ui.UIA_ValueValuePropertyId) or "", request.query):
                continue
            raw = doc.GetCurrentPattern(ui.UIA_TextPatternId)
            if not raw:
                continue
            text = raw.QueryInterface(ui.IUIAutomationTextPattern).DocumentRange.GetText(14000)
            if hwnd != win32gui.GetForegroundWindow() or not matches(
                doc.GetCurrentPropertyValue(ui.UIA_ValueValuePropertyId) or "", request.query
            ):
                continue
            if text and len(text) > 120 and "安全验证" not in text and request.query in text:
                found = True
                names = mentions(text, request.project)
                if names:
                    return True, sorted(names)[:2]
        return found, []
    finally:
        comtypes.CoUninitialize()
