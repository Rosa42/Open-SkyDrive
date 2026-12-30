"""Generate a two-scene chart directly from cache.json. No inference or source images."""

import argparse
import json
import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

NAVY, MUTED, LINE = "#112b46", "#50647a", "#d6e1e9"
BLUE, ORANGE = "#086faf", "#cd4d1b"


def draw(path, fonts):
    data = json.loads((path / "cache.json").read_text("utf-8"))
    img = Image.new("RGB", (1500, 890), "white")
    g = ImageDraw.Draw(img)

    def text(x, y, label, size=22, color=NAVY, strong=False, anchor="lm"):
        face = fonts / ("msyhbd.ttc" if strong else "msyh.ttc")
        g.text((x, y), str(label), fill=color, font=ImageFont.truetype(str(face), size), anchor=anchor)

    text(52, 53, "只重算变化图块，速度与定位质量会怎样变？", 37, strong=True)
    text(52, 101, "L8 单样例查询   /   相邻帧按采集顺序排列   /   仅用可见前景颜色作评分代理", 23, MUTED)
    for i, (name, color) in enumerate([("完整重算", BLUE), ("稀疏更新", ORANGE)]):
        x = 1035 + i * 225
        g.line((x, 55, x + 49, 55), fill=color, width=6)
        text(x + 62, 54, name, 23, color, True)
    all_rows = data["A1"]["rows"] + data["E3"]["rows"]
    max_ms = math.ceil(max(max(r["dense_ms"], r["sparse_ms"]) for r in all_rows) / 30) * 30
    min_ap = min(
        0.7, math.floor(min(r["layers"]["8"][k]["ap"] for r in all_rows for k in ("full", "sparse")) * 10) / 10
    )
    for col, (scene, title) in enumerate([("A1", "A1   交换杯子"), ("E3", "E3   移动卡片")]):
        left = 142 + col * 724
        width = 585
        rows = data[scene]["rows"]
        text(left, 161, title, 27, strong=True)
        text(left + width, 161, f"{len(rows)} 帧更新", 20, MUTED, anchor="rm")

        horizontal = width / (len(rows) - 1)

        def x(j, left=left, step=horizontal):
            return round(left + step * j)

        for pos, (name, hi, lo) in enumerate([("每帧耗时（ms）", max_ms, 0), ("前景检索 AP", 1, min_ap)]):
            ytop = 240 + pos * 278
            h = 170
            text(left, ytop - 37, name, 20, MUTED)

            def y(value, ytop=ytop, hi=hi, step=h / (hi - lo)):
                return round(ytop + step * (hi - value))

            for tick in (lo, (lo + hi) / 2, hi):
                g.line((left, y(tick), left + width, y(tick)), fill=LINE, width=2)
                text(left - 15, y(tick), f"{tick:g}", 19, MUTED, anchor="rm")
            for method, metric, color in [("full", "dense_ms", BLUE), ("sparse", "sparse_ms", ORANGE)]:
                values = [r[metric] if pos == 0 else r["layers"]["8"][method]["ap"] for r in rows]
                g.line([(x(j), y(v)) for j, v in enumerate(values)], fill=color, width=4, joint="curve")
        for j in [0, len(rows) // 2, len(rows) - 1]:
            text(x(j), 716, rows[j]["i"], 20, MUTED, anchor="mm")
        for j, r in enumerate(rows):
            color = ORANGE if r["layers"]["8"]["sparse"]["peak_changed"] else LINE
            g.rectangle((x(j) - 6, 752, x(j) + 6, 780), fill=color)
        flips = sum(r["layers"]["8"]["sparse"]["peak_changed"] for r in rows)
        text(left, 819, f"检索最高分位置改变   {flips} / {len(rows)}", 22, strong=True)
    text(750, 863, "横轴为原视频帧序号。底部色带中，橙色表示两种方法选中的图块不同。", 19, MUTED, anchor="mm")
    img.save(path / "cache.png")


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("directory", type=Path, nargs="?", default=Path(__file__).parent)
    p.add_argument("--fonts", type=Path, default=Path("C:/Windows/Fonts"))
    args = p.parse_args()
    draw(args.directory, args.fonts)
