"""Render numerical probe data. No model, network, or external assets besides the source frames."""

import os
from functools import lru_cache
from lab import cv, np, load, OUT, FIG, image, read_json, MAPS, unit, WORDS
from annotations import BOXES, QUERIES
from PIL import Image, ImageFont, ImageDraw
from measure import heat, pca, visible

BG = "#101727"
PANEL = "#19243a"
FG = "#f5f8ff"
TONE = "#afc1d7"
MINT = "#6ce6c1"
GOLD = "#ffca76"
RED = "#fb8899"
BLUE = "#8fbffc"
ZH = ["鱼", "企鹅", "冰台", "冰锥", "杯子", "球", "卡片", "按钮", "文字区"]


@lru_cache(None)
def font(s, bold):
    return ImageFont.truetype(
        os.environ.get(
            "LATENT_BOLD" if bold else "LATENT_FONT",
            "C:/Windows/Fonts/msyhbd.ttc" if bold else "C:/Windows/Fonts/msyh.ttc",
        ),
        s,
    )


def label(im, x, y, text, size=18, fill=FG, b=False):
    ImageDraw.Draw(im).text((x, y), str(text), font=font(size, b), fill=fill, anchor="lt")


def frame(w, h, title, sub):
    a = Image.new("RGB", (w, h), BG)
    label(a, 32, 24, title, 31, FG, True)
    label(a, 32, 74, sub, 18, TONE)
    return a


def palette(m, lo=None, hi=None):
    if lo is None:
        lo, hi = np.percentile(m, [2, 99.7])
    norm = np.clip((m - lo) / max(1e-12, hi - lo), 0, 1)
    return cv.applyColorMap(np.uint8(norm * 255), cv.COLORMAP_INFERNO)[:, :, ::-1].copy()


def crop(z, w):
    # Invert the 36-pixel top/bottom padding, retaining actual token boundaries.
    return (
        Image.fromarray(z)
        .resize((960, 672), Image.Resampling.NEAREST)
        .crop((0, 36, 960, 636))
        .resize((w, w * 5 // 8), Image.Resampling.NEAREST)
    )


def screen(key, w):
    return Image.fromarray(cv.resize(image(key), (w, w * 5 // 8), interpolation=cv.INTER_AREA)[:, :, ::-1])


def overlay(m, key, w):
    valid = visible(m, load(key, "xy"))
    lo, hi = np.percentile(m[valid], [10, 100])
    return Image.blend(screen(key, w), crop(palette(m, lo, hi), w), 0.68)


def mark(im, pt, color=MINT, r=9):
    s = im.width / 1280
    x, y = pt[0] * s, pt[1] * s
    d = ImageDraw.Draw(im)
    d.ellipse((x - r, y - r, x + r, y + r), outline="#122032", width=4)
    d.ellipse((x - r, y - r, x + r, y + r), outline=color, width=2)


def rect(im, box, col, width=2):
    ImageDraw.Draw(im).rectangle(tuple(np.rint(np.array(box) * im.width / 1280).astype(int)), outline=col, width=width)


def write(im, name):
    FIG.mkdir(exist_ok=True, parents=True)
    im.save(FIG / name)


def atlas():
    layers = read_json(OUT / "layers.json")
    results = read_json(OUT / "query.json")
    w = 320
    allrows = {}
    for layer in MAPS:
        f = load("R-0", layer)
        v = visible(f, load("R-0", "xy"))
        z, _ = pca(f, v)
        lo, hi = np.percentile(z[v], [2, 98], axis=0)
        rgb = np.uint8(np.clip((z - lo) / (hi - lo), 0, 1) * 255)
        m = np.linalg.norm(f, axis=-1)
        q, p = heat("R-0", layer, QUERIES[0][2], "R-0")
        r, _ = heat("R-0", layer, QUERIES[0][2], "R-523")
        allrows[layer] = [
            crop(rgb, w),
            crop(palette(m, *np.percentile(m[v], [2, 98])), w),
            overlay(q, "R-0", w),
            overlay(r, "R-523", w),
        ]
    for title, order in [("layers.png", MAPS), ("sample.png", ["RGB", "L1", "L8", "L12", "L16", "LM"])]:
        im = frame(
            1500,
            218 * len(order) + 214,
            "从像素到融合词元   /   单个鱼图块读出了什么",
            "第一关右侧鱼群左一作为查询。PCA 与范数逐层缩放，余弦图逐图从 P10 到最大值着色。亮色代表高响应，跨层请比较排名。",
        )
        for j, t in enumerate(
            ["前三主成分  ·  独立配色", "特征范数  ·  P2–P98", "同帧余弦  ·  绿圈为查询", "第五关余弦  ·  无新查询"]
        ):
            label(im, 155 + 333 * j, 118, t, 17, MINT, True)
        for i, k in enumerate(order):
            y = 153 + 218 * i
            label(im, 32, y + 12, k, 26, FG, True)
            label(im, 32, y + 63, "有效秩", 15, TONE)
            label(im, 32, y + 88, f"{layers[k]['effective_rank']:.1f}", 19)
            label(im, 32, y + 126, "第五关 AP", 15, TONE)
            label(im, 32, y + 150, f"{results[0]['layers'][k]['ap']:.3f}", 20, GOLD, True)
            for j, pic in enumerate(allrows[k]):
                if j == 2:
                    mark(pic, QUERIES[0][2])
                im.paste(pic, (155 + j * 333, y))
        label(
            im,
            32,
            im.height - 45,
            "WorldSeek Mini  ·  960 × 672   /   图中已去灰边。池化前网格 60 × 42，池化后 20 × 14。AP 的正例为物体框覆盖的代表格。",
            16,
            TONE,
        )
        write(im, title)
    plot = frame(
        1400,
        852,
        "框内与框外的余弦分布   /   第一关",
        "按格对计权。每组曲线各自归一化，横轴均为 −1 到 1，纵轴为 50 个等宽区间内的占比。冰台大框贡献较多，框内不等同于纯前景。",
    )
    draw = ImageDraw.Draw(plot)
    for i, (nm, col) in enumerate([("同一框内", MINT), ("同类异框", GOLD), ("异类框", RED), ("框外未标注", BLUE)]):
        label(plot, 36 + i * 244, 120, nm, 19, col, True)
    for i, k in enumerate(["RGB", "L1", "L8", "L12", "L16", "LM"]):
        x, y = 35 + (i % 3) * 450, 180 + (i // 3) * 322
        label(plot, x, y, k, 20, FG, True)
        draw.rectangle((x, y + 44, x + 407, y + 245), fill=PANEL)
        for j in range(1, 4):
            draw.line((x + 102 * j, y + 44, x + 102 * j, y + 245), fill="#30405b")
        for j, (name, col) in enumerate(
            zip(["inside", "same_class", "different", "outside"], [MINT, GOLD, RED, BLUE], strict=True)
        ):
            a = layers[k]["pairs"][name]
            v = np.array(a["bins"]) / max(a["n"], 1)
            draw.line([(x + 4 + 8.14 * b, y + 244 - 195 * p) for b, p in enumerate(v)], fill=col, width=3)
            label(plot, x + 76 + j * 80, y + 8, f"{a['q10_50_90'][1]:.3f}", 16, col, True)
        for off, t in [(0, "−1"), (201, "0"), (395, "1")]:
            label(plot, x + off, y + 254, t, 16, TONE)
    label(plot, 35, 809, "顶部彩色数值为各组中位数。图中同类异框包含不同鱼与不同冰台，未标区仍可能包含物体。", 16, TONE)
    write(plot, "distributions.png")


def examples():
    data = read_json(OUT / "query.json")
    for index, (word, src, pt, dest) in enumerate(QUERIES[:2]):
        order = ["RGB", "L1", "L8", "L12", "L16"]
        text = "鱼群检索   /   计分栏图标也有响应" if not index else "企鹅检索   /   同一个查询跨越姿态和位置变化"
        im = frame(
            1460,
            776,
            text,
            "同一人工查询点跨关卡匹配。白色数字给出物体代表格在全图中的最高名次。查询点仅用于检索，模型没有获得目标框。",
        )
        for i, k in enumerate([None, *order]):
            x, y = 30 + 474 * (i % 3), 119 + 323 * (i // 3)
            if k is None:
                pic = screen(src, 450)
                mark(pic, pt)
                cap = "第一关   ·   绿圈为查询点"
            else:
                m, _ = heat(src, k, pt, dest)
                pic = overlay(m, dest, 450)
                row = data[index]["layers"][k]
                ranks = row["best_ranks"]
                cap = f"{k}      AP {row['ap']:.3f}     最高排名 {min(ranks)}"
                if not index:
                    cap += f"     图标 {row['hud_rank']}"
                for j, b in enumerate(BOXES[dest][word]):
                    px, py = np.array(b).reshape(2, 2).mean(0)
                    xx, yy = px * 450 / 1280, py * 450 / 1280
                    ty = yy - 40 if j % 2 == 0 else yy + 17
                    draw = ImageDraw.Draw(pic)
                    draw.line((xx, yy, xx, ty + 9), fill="white", width=1)
                    draw.text(
                        (xx, ty + 9),
                        str(ranks[j]),
                        font=font(15, True),
                        fill=FG,
                        anchor="mm",
                        stroke_width=2,
                        stroke_fill=BG,
                    )
                if not index:
                    mark(pic, (396, 141), GOLD)
            im.paste(pic, (x, y))
            label(im, x, y + 289, cap, 17, MINT if k is None else FG, True)
        write(im, word + ".png")
    im = frame(
        1510,
        1980,
        "九种单图块查询   /   样例和文字的响应不同",
        "第一列为源帧。第 2–4 列用同一查询向量扫描目标帧，末列直接比较融合后局部词元与英文文本。每张图独立着色，亮度不表示置信度。",
    )
    for j, name in enumerate(["人工指定  ·  绿圈", "RGB", "第 8 层", "第 12 层", "仅文本  ·  LM"]):
        label(im, 109 + j * 280, 122, name, 17, MINT, True)
    for i, (word, key, pt, dest) in enumerate(QUERIES):
        y = 160 + i * 199
        label(im, 22, y + 15, ZH[i], 20, FG, True)
        label(im, 22, y + 58, dest, 14, TONE)
        a = screen(key, 266)
        mark(a, pt)
        im.paste(a, (109, y))
        label(im, 109, y + 170, key, 14, TONE)
        for j, k in enumerate(["RGB", "L8", "L12", "LM"]):
            if k == "LM":
                m = unit(load(dest, k)) @ load("words", "menu")[WORDS.index(word)]
                title = word
            else:
                m, _ = heat(key, k, pt, dest)
                title = "AP %.3f" % data[i]["layers"][k]["ap"]
            xx = 389 + j * 280
            im.paste(overlay(m, dest, 266), (xx, y))
            label(im, xx, y + 170, title, 14, TONE)
    write(im, "objects.png")


if __name__ == "__main__":
    atlas()
    examples()
