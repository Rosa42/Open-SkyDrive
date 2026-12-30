"""Render an annotated geometry diagram from evidence, without frame crops or pixel data."""
from functools import lru_cache
import json
from pathlib import Path
import os

from PIL import Image, ImageDraw, ImageFont

from run import OUT, TMP, read

S = 2
img = Image.new("RGB", (1480*S, 960*S), "#F4F6FA")
draw = ImageDraw.Draw(img)
navy, dim, blue, teal, red = "#142741", "#52657A", "#275ECC", "#007866", "#B44425"
white = "#FFFFFF"


@lru_cache
def font(px, bold):
    root = Path(os.environ["SystemRoot"])/"Fonts"
    return ImageFont.truetype(str(root/("msyhbd.ttc" if bold else "msyh.ttc")), px*S)


def label(x, y, s, size=18, color=navy, bold=False, align="lm"):
    draw.text((S*x, S*y), s, fill=color, font=font(size, bold), anchor=align)


def rect(x, y, w, h, color, line=None, radius=10):
    draw.rounded_rectangle((int(S*x), int(S*y), int(S*(x+w)), int(S*(y+h))),
                           radius=radius*S, fill=color, outline=line, width=2*S)


def panel(row, x, y):
    rect(x, y, 184, 124, white, "#DBE2EC", 9)
    def paint(box, color, line=None, radius=4):
        l, t, r, b = box
        rect(x+6+l*.43, y+5+t*.43, (r-l)*.43, (b-t)*.43, color, line, radius)
    for region in row["regions"]:
        if region == row["reference"]:
            paint(region, "#E0E9FF", "#99B2E9")
        else:
            paint(region, "#E9EDF2")
    for patch in row["candidates"]:
        paint(patch, "#9AAABD", radius=3)
    paint(row["subject"], "#FF743B", "#AA3914", 3)


def main():
    with (TMP/"lists.jsonl").open(encoding="utf8") as stream:
        a, b = (json.loads(next(stream)) for _ in range(2))
    assert a["goal"] == b["goal"] == dict(rank=3, axis=1, region=2, direction="enter")
    assert a["pixels"][4] == b["pixels"][4]
    label(48, 40, "01    /    主体与状态变化                                     非游戏留出样例    ·    双栏列表  200", 18, blue, True)
    label(46, 101, "最后一帧完全相同，为什么只有一次该确认？", 39, navy, True)
    label(48, 157, "指令　首帧从上往下第 3 张卡片，是否曾稳定进入右栏？　两侧各连续出现两帧才算一次变化。", 21)
    rect(48, 193, 20, 12, "#FF743B", "#AA3914", 3)
    label(80, 199, "跟踪器选中的卡片", 17, dim)
    rect(276, 191, 20, 16, "#E0E9FF", "#99B2E9", 3)
    label(309, 199, "参照栏", 17, dim)
    label(430, 199, "由候选框重绘，颜色仅供讲解。两条记录使用同一指令。", 17, dim)
    xs = [152+201*i for i in range(5)]
    rect(xs[4]-7, 235, 198, 513, "#DFE8FA", radius=12)
    for i, x in enumerate(xs):
        label(x+92, 258, f"第 {i+1} 帧   ·   {8+i*60} ms", 17, blue if i == 4 else dim, True, "mm")
    label(1294, 258, "截止 290 ms", 18, dim, True, "mm")
    captions = [["栏外", "栏外稳定", "移入", "进入成立", "回到栏外 1 帧"],
                ["栏内", "栏内稳定", "移出", "离开成立", "仍在栏外"]]
    for k, trial in enumerate([a, b]):
        y = 292+k*230
        track = trial["groups"]["track"]
        yes = track["score"]["decision"] == "confirm"
        assert yes == (k == 0)
        label(79, y+48, "甲" if yes else "乙", 31, navy, True, "mm")
        label(79, y+91, "先外后内" if yes else "先内后外", 16, dim, False, "mm")
        for i, row in enumerate(track["rows"]):
            panel(row, xs[i], y)
            label(xs[i]+92, y+156, captions[k][i], 19, blue if i in (3, 4) else navy, i in (3, 4), "mm")
        rect(1172, y, 256, 124, "#D8F1E8" if yes else white)
        label(1300, y+41, "确认" if yes else "继续观察", 27, teal if yes else navy, True, "mm")
        label(1300, y+87, "已见稳定进入" if yes else "只见稳定离开", 17, dim, False, "mm")
    label(48, 723, "事后核对", 18, blue, True)
    assert all(t["truth"][5]["relation"] is False for t in (a, b))
    label(155, 723, "第 6 帧到达于 308 ms，两次都在栏外。这帧没有参与决定，也不能抹去此前已经看到的进入。", 18, navy)
    result = read(OUT/"result.json")
    s = next(r for r in result["comparisons"] if r["group"] == "track" and r["scene"] == "holdout")
    assert s["hidden_false"] == 32 and s["unsafe_unknown"] == 64
    rect(40, 779, 1400, 146, navy, radius=16)
    label(70, 818, "更难的反例    /    采样之间换人    ·    两组留出合计", 22, "#FFB397", True)
    label(70, 865, "两个同外观对象，互换与未互换的两种历史可逐像素相同。", 19, white)
    label(70, 896, "没有能区分身份的新证据时，两种情况都应答未知。", 19, white)
    for x, n, name in [(900, 32, "成对场景"), (1090, 64, "无依据确认"), (1290, 32, "实际认错人")]:
        label(x, 835, str(n), 36, white, True, "mm")
        label(x, 886, name, 18, "#D2DDED", False, "mm")
    img.save(OUT/"timeline.png")


if __name__ == "__main__":
    main()
