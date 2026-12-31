"""Evaluate transient evidence on isolated, offline fixtures. No references reach the observer."""

import argparse
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path
from time import perf_counter

from PIL import Image

from probe_facts import example
from visual_delta import field_label, observe, verdict
import route_hint  # noqa: F401  # Project scripts for the existing OCR process.
from screen_control.scene import TextReader

HTML = """<!doctype html><meta charset="utf-8"><style>
*{font:20px Arial}body{margin:80px 160px;color:#222;background:#f6f8fa}
input,button{display:block;background:white;border:1px solid #888;padding:10px}
input{width:450px;margin:5px 0 25px}
input:hover,button:hover{background:#def}
input:focus{background:white;outline:2px solid #2668df}
h2{font-size:26px}section{background:white;border:1px solid #666;width:280px;padding:10px}
body.alt{margin:180px 510px}body.alt input{width:270px;border-radius:6px;font-size:16px}
</style><h2>Address book</h2><label>Account<input id="first"></label>
<label>Company<input id="second"></label>
<button id="more" onclick="document.querySelector('section').hidden=false">Actions</button>
<section hidden>Copy contact<p>Share</p>Remove</section>
<button id="details" onclick="document.querySelector('dialog').showModal()">Details</button>
<dialog><h2>Contact details</h2>Local device<p><button>Close</button></p></dialog>"""


def render(browser):
    from playwright.sync_api import sync_playwright

    with sync_playwright() as p:
        driver = p.chromium.launch(executable_path=str(browser), headless=True, args=["--disable-background-networking"])
        try:
            page = driver.new_page(viewport={"width": 1920, "height": 1080}, offline=True)
            for alt in (False, True):
                for name, selector, method, label, expected in (
                    ("idle", None, None, "", ""),
                    ("first", "#first", "focus", "Account", ""),
                    ("second", "#second", "focus", "Company", ""),
                    ("hover", "#first", "hover", "", ""),
                    ("button", "#more", "hover", "", ""),
                    ("menu", "#more", "click", "", "Copy contact"),
                    ("dialog", "#details", "click", "", "Contact details"),
                ):
                    page.mouse.move(0, 0)
                    page.set_content(HTML if not alt else HTML.replace(
                        "</style>", '</style><body class="alt">'))
                    if selector:
                        getattr(page.locator(selector), method)()
                    if label:
                        assert page.locator(selector + ":focus").count() == 1
                    if expected:
                        overlay = page.locator("section" if name == "menu" else "dialog")
                        assert overlay.is_visible() and overlay.inner_text().startswith(expected)
                    if not label:
                        assert not page.locator("input:focus").count()
                    snap = page.screenshot(caret="initial")
                    yield alt, name, Image.open(BytesIO(snap)).convert("RGB"), dict(field=label, heading=expected)
        finally:
            driver.close()


def drawings():
    for dark in (False, True):
        for name in ("idle", "input0", "input1", "hover", "button", "menu", "dialog"):
            yield dark, name, *example(dark, name)


def measure(cases, reader):
    rows = []
    for layout, case, image, expected in cases:
        start = perf_counter()
        lines = reader.read(image)
        if case == "idle":
            prior = image, lines
        view = observe(image, lines, prior)
        ms = round(1000*(perf_counter()-start), 2)
        rows.append(dict(layout=layout, case=case, expected=expected, label=field_label(view),
                         target=verdict(view, expected["heading"]), ms=ms,
                         new=[r["text"] for r in view["rows"] if r["status"] == "appeared"],
                         digest=sha256(image.tobytes()).hexdigest()))
    return rows


def score(rows):
    pos = [r for r in rows if r["expected"]["field"]]
    neg = [r for r in rows if not r["expected"]["field"]]
    headers = [r for r in rows if r["expected"]["heading"]]
    return dict(focus=len(pos), correct=sum(r["expected"]["field"] == r["label"] for r in pos),
                miss=sum(not r["label"] for r in pos), unfocused=len(neg),
                false_alarm=sum(bool(r["label"]) for r in neg), headings=len(headers),
                seen=sum(r["target"] == "appeared" for r in headers),
                unrelated_additions=sum(bool(r["new"]) and not r["expected"]["heading"] for r in rows))


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("browser", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError("choose a new output")
    reader = TextReader()
    results = {}
    try:
        for name, cases in (("drawings", drawings()), ("browser", render(args.browser))):
            rows = measure(cases, reader)
            results[name] = dict(rows=rows, scores=score(rows))
            print(name, score(rows), flush=True)
    finally:
        reader.close()
    with args.output.open("x", encoding="utf8") as f:
        json.dump(results, f, indent=2)
        f.write("\n")
