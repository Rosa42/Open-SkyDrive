"""Offline, screenshot-only Arena staging for the evaluator.

One fresh Chromium per run. Never supply the host, paths, task keys, prompt
catalogue, settings or result downloads to the policy. Only the selected
redacted public instruction, grab() bytes and optional live audio cross over.
"""

from __future__ import annotations

import hashlib
import json
import math
import re
from contextlib import ExitStack
from pathlib import Path

import cv2
import numpy as np


# Lobby order. Fingerprints are of the *visible* card ID in the upper left
# (Windows, Playwright headless shell 1228, 1280x800, English, scale 1).
# Fail closed instead of handing an unrelated task's instruction to a policy.
_CARD = {
    "A1": "9e39d19a9e911987",
    "A2": "a78a06eda9c7ffe7",
    "B1": "bc4b89eba9348ffa",
    "B2": "368340c91896b439",
    "B3": "a9c17afbe23bde8f",
    "C1": "6cacf16b556f6674",
    "C2": "12cdadcd8141900a",
    "D1": "b7a1ecc45ff0e75f",
    "D2": "dd1d3e622ee1c866",
    "E1": "704dfa8d8954c360",
    "E2": "b5a1e0a88de14825",
    "E3": "cd924ac1bc626f78",
    "E4": "f3d92cfb0b17cb8b",
}
TASKS = tuple(_CARD)
_MODES = {"1a28248043cf08cf", "2f0f9235aa0c8ce5", "8d345b4ccc01562c", "2919addd010efcfb"}
_KEY = re.compile(r"[a-zA-Z0-9]|Arrow(Left|Right|Up|Down)|Enter|Space|Backspace|Delete|Shift")
_TEXT = re.compile(r"[a-zA-Z0-9 ()=+*/:,.$\-]{1,80}")
_SIZE = {"width": 1280, "height": 800}
_DEFAULT = Path(__file__).resolve().parents[2] / ".scratch" / "semantic-host" / "arena"


def _fingerprint(crop):
    return hashlib.sha256(crop.tobytes()).hexdigest()[:16]


def _start_row(image, task):
    """Check visible identity, Start button and AI / continuous / official badge."""
    if image.shape != (800, 1280, 3) or _fingerprint(image[34:46, 68:87, 1] > 120) != _CARD[task]:
        return None
    light = image[:, 380:544].mean(axis=2) > 140
    rows = np.flatnonzero(light.mean(axis=1) > 0.94)
    if not 51 <= len(rows) <= 55 or rows[-1] - rows[0] >= 56:
        return None
    y = round(float(rows.mean()))
    badge = image[y + 118 : y + 151, 450:832, 1]
    return y if _fingerprint(badge > 155) in _MODES else None


def _point(x, y):
    if not (math.isfinite(x) and math.isfinite(y) and 0 <= x < 1280 and 96 <= y < 800):
        raise ValueError("outside the play area")
    return x, y


def _key(key):
    if not _KEY.fullmatch(key):
        raise ValueError("not a game key")
    return key


def _decode(data):
    return cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)


def _redact(image, quality):
    # The public game HUD also repeats the task name and ID. Same mask for all
    # games, applied to captured pixels only. Input coordinates stay unchanged.
    image[:96] = 0
    ok, buf = cv2.imencode(".jpg", image, [cv2.IMWRITE_JPEG_QUALITY, quality])
    if not ok:
        raise RuntimeError("could not encode screenshot")
    return buf.tobytes()


def _footer(image):
    """The purple Agent badge identifies an older UI with a run ID footer."""
    badge = image[20:41, 930:1016].astype(int)
    return np.count_nonzero((badge[:, :, 0] > 170) & (badge[:, :, 0] - badge[:, :, 1] > 50)) > 80


def _report_panel(image):
    """Visible shared intermission / final panel border, tolerant of JPEG."""
    pixels = image[[113, 330, 155, 330], [408, 396, 879, 879]].astype(int)
    outside = image[[292, 290], [363, 912]].astype(int)
    return bool(np.max(np.abs(pixels - [44, 28, 19])) <= 7 and np.max(np.abs(outside - [25, 14, 9])) <= 7)


def _report_button(image):
    """Only click Save log when the stable, lossless Test complete heading is visible."""
    if _report_panel(image) and _fingerprint(image[160:195, 415:600, 1] > 150) == "9d3024d070791f4c":
        return (815, 735)
    return None


def _run_complete(image):
    """The older full-width results dialog is headed RUN COMPLETE."""
    return _fingerprint(image[116:138, 120:263, 1] > 115) in {
        "da52f9d1b26df60b",  # default renderer
        "7c92675eaff94525",  # D3D11
    }


def _possible_summary(image):
    """Route plausible full-width result screens to the evaluator only."""
    return (
        1400 <= np.count_nonzero(image[143:165, 112:340, 1] > 150) <= 2300
        and 175 <= np.count_nonzero(image[116:138, 120:263, 1] > 115) <= 350
    )


def _score(value):
    return type(value) is int and 0 <= value <= 1000


def _ten_round_summary(report):
    """The older official format reports the total points out of 1000."""
    rows, summary = report.get("rounds"), report.get("summary", {})
    if not (
        report.get("player", {}).get("type") == "agent"
        and report.get("mode") == "ladder"
        and report.get("endedAt")
        and isinstance(rows, list)
        and len(rows) == summary.get("rounds") == 10
        and summary.get("max") == 1000
        and _score(report.get("score"))
        and all(
            isinstance(row, dict)
            and row.get("level") == index // 2 + 1
            and type(row.get("correct")) is bool
            and _score(row.get("points"))
            for index, row in enumerate(rows)
        )
        and sum(row["correct"] for row in rows) == summary.get("correct")
        and sum(row["points"] for row in rows) == report["score"] == summary.get("score")
    ):
        raise ValueError("unexpected or incomplete ten-round report")
    return {
        "role": "agent",
        "mode": "ladder",
        "complete": True,
        "valid": 10,
        "passed": summary["correct"],
        "average": report["score"],
    }


def _summary(report, *, ten_rounds=False):
    """Only post-run metadata is returned. Do not forward logs to a policy."""
    if ten_rounds:
        return _ten_round_summary(report)
    keys = ("lang", "role", "mode", "initialLevel", "complete", "valid", "passed", "average")
    out = {key: report.get(key) for key in keys}
    rows = report.get("rounds")
    if not (
        out["lang"] == "en"
        and out["role"] == "agent"
        and out["mode"] == "ladder"
        and out["initialLevel"] == 1
        and out["complete"] is True
        and out["valid"] == 5
        and type(out["passed"]) is int
        and 0 <= out["passed"] <= 5
        and _score(out["average"])
        and isinstance(rows, list)
        and len(rows) == 5
        and all(
            isinstance(row, dict)
            and row.get("level") == index
            and row.get("voided") is False
            and type(row.get("pass")) is bool
            and _score(row.get("score"))
            and all(row.get(k) == out[k] for k in ("role", "lang", "mode"))
            for index, row in enumerate(rows, 1)
        )
        and sum(row["pass"] for row in rows) == out["passed"]
        and round(sum(row["score"] for row in rows) / 5) == out["average"]
    ):
        raise ValueError("unexpected or incomplete official report")
    return out


class ArenaHost:
    """Privileged evaluator-side object. Do not expose this object to policy code."""

    def __init__(self, root=_DEFAULT, chrome=None, *, quality=90, audio=True, render="default"):
        self.root = Path(root).resolve(strict=True)
        self.chrome = str(chrome) if chrome else None
        self.quality = quality
        self.audio = audio
        if render not in ("default", "d3d11"):
            raise ValueError("unrecognized renderer request")
        self.render = render
        self._phase = "new"
        self.intermission = False
        self._has_footer = False
        self._unconfirmed = 0
        self._holding = False
        self._stack = ExitStack()

    def __enter__(self):
        from playwright.sync_api import sync_playwright

        if self._phase != "new":
            raise RuntimeError("one browser per attempt")
        with ExitStack() as stack:
            pw = stack.enter_context(sync_playwright())
            self.browser = pw.chromium.launch(
                executable_path=self.chrome,
                headless=True,
                args=[
                    "--disable-background-networking",
                    *(
                        ["--enable-gpu", "--use-angle=d3d11"]
                        if self.render == "d3d11"
                        else ["--enable-unsafe-swiftshader"]
                    ),
                ],
                ignore_default_args=["--mute-audio"] if self.audio else [],
            )
            stack.callback(self.browser.close)
            context = self.browser.new_context(
                viewport=_SIZE,
                device_scale_factor=1,
                locale="en-US",
                offline=True,
                accept_downloads=True,
                service_workers="block",
            )
            self.page = context.new_page()
            self._stack = stack.pop_all()
        self._phase = "lobby"
        return self

    def __exit__(self, *exc):
        self._phase = "closed"
        self._stack.close()

    def prepare(self, task: str) -> str:
        if self._phase != "lobby" or task not in TASKS:
            raise ValueError("prepare one listed task in a fresh host")
        prompts = json.loads(Path(__file__).with_name("arena_prompts.json").read_text("utf-8"))
        self._phase = "staging"
        page = self.page
        page.goto((self.root / "index.html").as_uri() + "?lang=en")
        self.wait(450)
        page.mouse.click(1205, 42)  # Global settings
        self.wait(260)
        page.mouse.click(508, 236)  # AI Agent; fresh default is Continuous, official, L1.
        self.wait(150)
        page.mouse.click(1073, 123)  # Done
        self.wait(330)
        i = TASKS.index(task)
        if i >= 12:
            page.mouse.move(157, 330)
            page.mouse.wheel(0, 1000)
            self.wait(440)
        page.mouse.click(190 + i % 4 * 300, 261 + i // 4 * 230 if i < 12 else 598)
        for _ in range(10):
            self.wait(250)
            row = _start_row(_decode(page.screenshot(type="png")), task)
            if row is not None:
                self._start_y = row
                self._phase = "ready"
                return prompts[task]
        raise RuntimeError("could not verify visible English task and AI continuous official mode")

    def start(self):
        if self._phase != "ready":
            raise RuntimeError("no prepared attempt")
        self._phase = "starting"
        self.page.mouse.click(632, self._start_y)
        self._phase = "playing"

    def _active(self):
        if self._phase != "playing":
            raise RuntimeError("no active attempt")

    @property
    def finished(self):
        return self._phase in ("settled", "saved")

    def grab(self) -> bytes | None:
        image = self.grab_image()
        return None if image is None else _redact(image, self.quality)

    def grab_image(self):
        """Return only a redacted BGR frame, avoiding a second JPEG round trip."""
        if self.finished:
            return None
        self._active()
        raw = self.page.screenshot(type="jpeg", quality=95)
        image = _decode(raw)
        self._has_footer = self._has_footer or _footer(image)
        if self._has_footer:
            image[624:680] = 0
        self.intermission = _report_panel(image)
        if _possible_summary(image):
            if _run_complete(_decode(self.page.screenshot(type="png"))):
                self._phase = "settled"
                return None
            # A new renderer may change the heading. Do not feed a possible
            # result, task identity or replay controls back to the policy.
            self._unconfirmed += 1
            self.intermission = True
            if self._unconfirmed >= 5:
                raise RuntimeError("unverified result screen")
            return np.zeros_like(image)
        self._unconfirmed = 0
        if self.intermission:
            if np.count_nonzero(image[725:745, 780:850, 1] > 125) > 50:
                check = _decode(self.page.screenshot(type="png"))
                if _report_button(check):
                    self._phase = "settled"
                    return None
            # Hide the whole panel including scores, not just its title.
            return np.zeros_like(image)
        image[:96] = 0
        return image

    def save_result(self, folder):
        if self._phase != "settled":
            raise RuntimeError("no new completed result")
        folder = Path(folder)
        png, log = folder / "result.png", folder / "result.json"
        if png.exists() or log.exists():
            raise FileExistsError("use a fresh folder for each attempt")
        screen = self.page.screenshot(type="png")
        image = _decode(screen)
        ten_rounds = _run_complete(image)
        if ten_rounds:
            self.page.mouse.move(825, 502)
            self.page.mouse.wheel(0, 1300)
            self.wait(520)
            bottom = _decode(self.page.screenshot(type="png"))
            button = _fingerprint(bottom[717:737, 918:1066, 1] > 115)
            point = (984, 725) if button in {"f8d6d1b6cbe5debe", "0a56d30d951d3277"} else None
        else:
            point = _report_button(image)
        if point is None:
            raise RuntimeError("could not confirm result export button")
        png.write_bytes(screen)
        with self.page.expect_download(timeout=5000) as handle:
            self.page.mouse.click(*point)
        handle.value.save_as(log)
        self._phase = "saved"
        return _summary(json.loads(log.read_text("utf-8-sig")), ten_rounds=ten_rounds)

    def click(self, x, y):
        self._active()
        if not self.intermission:
            self.page.mouse.click(*self._play_point(x, y))

    def _play_point(self, x, y):
        if self._has_footer and y >= 624:
            raise ValueError("outside the play area")
        return _point(x, y)

    def move(self, x, y):
        self._active()
        self.page.mouse.move(*self._play_point(x, y))

    def down(self):
        self._active()
        if not self.intermission:
            self.page.mouse.down()
            self._holding = True

    def up(self):
        self._active()
        self.page.mouse.up()
        self._holding = False

    def release_held(self):
        """Only release a known prior press, including at the settlement boundary."""
        if not self._holding or self._phase not in ("playing", "settled"):
            return False
        self.page.mouse.up()
        self._holding = False
        return True

    def press(self, key):
        self._active()
        if not self.intermission:
            self.page.keyboard.press(_key(key))

    def key_down(self, key):
        self._active()
        if not self.intermission:
            self.page.keyboard.down(_key(key))

    def key_up(self, key):
        self._active()
        self.page.keyboard.up(_key(key))

    def type_text(self, text):
        self._active()
        if not _TEXT.fullmatch(text):
            raise ValueError("invalid typed text")
        if not self.intermission:
            self.page.keyboard.type(text)

    def wait(self, ms):
        self.page.wait_for_timeout(ms)
