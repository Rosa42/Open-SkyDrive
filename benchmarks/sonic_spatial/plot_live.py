"""Display fresh semantic publication counts per complete second, using raw traces."""

import gzip
import json
from PIL import Image, ImageDraw
from figures import label, BG, CARD, MUTED, INK, GREEN, BLUE, RED, DEST, RESULTS

RUNS = [
    ("main5", "480  全解码"),
    ("bounded5", "480  限积压"),
    ("mid5", "672  限积压"),
    ("shared5", "480  三项共载"),
    ("balanced", "480  共载调度"),
    ("mid3", "672  目标 3 Hz"),
]


def draw():
    im = Image.new("RGB", (1500, 254 + len(RUNS) * 184), BG)
    pen = ImageDraw.Draw(im)
    label(im, (43, 26), "每秒真正发布了几次新语义？", 38, INK, True)
    label(im, (45, 90), "按录制时钟回放    /    每格 1 秒，至少一个对象通过关联才计入    /    缓存沿用不计", 23, MUTED)
    for x, color, name in [(810, GREEN, "≥ 5 次"), (1010, BLUE, "3–4 次"), (1210, RED, "0–2 次")]:
        pen.rounded_rectangle((x, 42, x + 28, 70), 5, fill=color)
        label(im, (x + 41, 37), name, 22)
    for j in range(14):
        label(im, (370 + 63 * j, 143), f"{j + 1:02d}", 19, MUTED)
    label(im, (1250, 143), "≥ 3 次的秒数", 18, MUTED)
    for i, (run, name) in enumerate(RUNS):
        y = 181 + i * 184
        pen.rounded_rectangle((30, y - 4, 1470, y + 168), 12, fill=CARD)
        file = RESULTS / "live" / run
        summary = json.loads(file.with_suffix(".json").read_text(encoding="utf8"))["continuous"]
        with gzip.open(file.with_suffix(".json.gz"), "rt", encoding="utf8") as f:
            scenes = json.load(f)["scenes"]
        label(im, (54, y + 31), name, 24, INK, True)
        label(im, (54, y + 78), f"{summary['hz']['published']:.3f} Hz", 28, INK)
        label(im, (1280, y + 56), f"{summary['counts']['seconds_ge_3']} / 56", 28, INK, True)
        total = 0
        for row, scene in enumerate(["A1", "A2", "B3", "E3"]):
            s = scenes[scene]
            assert int((s["last_ms"] - s["first_ms"]) // 1000) == 14
            yy = y + 5 + row * 40
            label(im, (297, yy + 1), scene, 20, MUTED)
            for j in range(14):
                lo = s["first_ms"] + 1000 * j
                count = sum(c["status"] == "ok" and lo <= c["published_ms"] < lo + 1000 for c in s["calls"])
                total += int(count >= 3)
                xx = 355 + 63 * j
                color = GREEN if count >= 5 else BLUE if count >= 3 else RED
                pen.rounded_rectangle((xx, yy, xx + 56, yy + 33), 6, fill=color)
                label(im, (xx + 21, yy + 1), str(count), 20, BG, True)
        assert total == summary["counts"]["seconds_ge_3"]
    label(
        im,
        (43, im.height - 54),
        "每段取前 14 个完整秒。左侧均值含末尾不足一秒的输入。A1 原始录制存在长间断。",
        21,
        MUTED,
    )
    im.save(DEST / "live.png")


if __name__ == "__main__":
    draw()
