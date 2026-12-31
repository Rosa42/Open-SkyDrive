"""Local-only, fresh, headless Chromium pages. Evaluate real input effects in two lookalike forms."""

import argparse
from contextlib import ExitStack
from hashlib import sha256
from io import BytesIO
import json
from pathlib import Path

from PIL import Image

from probe_delta import HTML
from visible_policy import make_policy

GOAL = "Enter Athens in Company. Leave Account blank. Stop once Company reads Athens."
KEYS = {
    "enter": "Enter",
    "tab": "Tab",
    "shift+tab": "Shift+Tab",
    "esc": "Escape",
    "space": "Space",
    "backspace": "Backspace",
    "ctrl+a": "Control+a",
    "ctrl+z": "Control+z",
    "home": "Home",
    "end": "End",
    "left": "ArrowLeft",
    "right": "ArrowRight",
    "up": "ArrowUp",
    "down": "ArrowDown",
}


def form(bound):
    # Preserve identical pixels while removing HTML's built-in label activation.
    markup = HTML.split('<button id="more"')[0]
    if not bound:
        markup = markup.replace("<label>", "<span>").replace("</label>", "</span>")
    return markup


def send(page, move):
    name = move["action"]
    if name == "click":
        x, y = move["coordinate"]
        page.mouse.click(round(x * 1920 / 1000), round(y * 1080 / 1000))
    elif name == "key":
        chord = "+".join(move["keys"])
        if chord not in KEYS:
            return "unsupported"
        page.keyboard.press(KEYS[chord])
    elif name == "type":
        page.keyboard.type(move["text"])
    elif name == "terminate":
        return "stopped"
    elif name != "screenshot":
        raise ValueError("unsupported fixture action")
    return "continue"


def run(page, policy, bound, alt=False):
    html = form(bound)
    goal, expected = GOAL, "Athens"
    if alt:
        html = html.replace("</style>", '</style><body class="alt">').replace("Company", "District")
        goal, expected = GOAL.replace("Company", "District").replace("Athens", "Vienna"), "Vienna"
    page.set_content(html)
    page.mouse.move(0, 0)
    history = []
    observations = []
    status = "continue"
    for i in range(8):
        png = page.screenshot(caret="initial")
        if not i:
            with Image.open(BytesIO(png)) as image:
                initial = sha256(image.convert("RGB").tobytes()).hexdigest()
        # Only the public goal, this image and the previous requests are given to the planner.
        move = policy(goal, png, history.copy())
        status = send(page, move)
        # These values are private to the scorer, never part of the policy input.
        observations.append(
            dict(
                action=move["action"],
                target_focus=bool(page.locator("#second:focus").count()),
                entered=page.locator("#second").input_value() == expected,
                other_blank=not page.locator("#first").input_value(),
            )
        )
        if status != "continue":
            break
        history.append(move)
    return dict(
        bound=bound,
        status=status,
        initial=initial,
        observations=observations,
        decisions=policy.trace.events,
        success=observations[-1]["entered"] and all(x["other_blank"] for x in observations) and status != "unsupported",
    )


def compare(browser, model, *, alt=False, policy_class=None):
    from playwright.sync_api import sync_playwright

    rows = []
    with sync_playwright() as p:
        driver = p.chromium.launch(
            executable_path=str(browser), headless=True, args=["--disable-background-networking"]
        )
        try:
            for bound in (True, False):
                page = driver.new_page(viewport={"width": 1920, "height": 1080}, offline=True)
                try:
                    with ExitStack() as clients:
                        policy = make_policy(clients, model, policy_class=policy_class)
                        row = run(page, policy, bound, alt)
                        if policy_class:
                            row.update(offered=policy.offered, selected_candidate=policy.selected)
                        rows.append(row)
                finally:
                    page.close()
        finally:
            driver.close()
    if rows[0]["initial"] != rows[1]["initial"]:
        raise ValueError("different starting views")
    return rows


if __name__ == "__main__":
    cli = argparse.ArgumentParser()
    cli.add_argument("browser", type=Path)
    cli.add_argument("model", type=Path)
    cli.add_argument("output", type=Path)
    args = cli.parse_args()
    if args.output.exists():
        raise FileExistsError("new output required")
    rows = compare(args.browser, args.model)
    with args.output.open("x", encoding="utf8") as f:
        json.dump(rows, f, indent=2)
        f.write("\n")
    for row in rows:
        print(row["bound"], row["success"], row["observations"])
