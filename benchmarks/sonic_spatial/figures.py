"""Offline data plots. Proposals are never cropped or fed back into the network."""

import json
import os
from pathlib import Path
import cv2 as cv
import numpy as np
from PIL import Image, ImageDraw, ImageFont
from capture_maps import RESULTS, HERE, load, read
from tower import unit, region

DEST = HERE / "figures"
DEST.mkdir(exist_ok=True)
BG = "#101d2a"
CARD = "#192c3c"
INK = "#f1f7fd"
MUTED = "#b1c8da"
GREEN = "#5ce1b5"
RED = "#ff906c"
BLUE = "#70bffd"


def label(im, xy, text, size=22, color=INK, bold=False):
    name = "msyhbd.ttc" if bold else "msyh.ttc"
    f = ImageFont.truetype(str(Path(os.environ.get("WINDIR", "C:/Windows")) / "Fonts" / name), size)
    ImageDraw.Draw(im).text(xy, text, font=f, fill=color)


def tile(im, x, y, a):
    if isinstance(a, str):
        raise ValueError(a)
    im.paste(Image.fromarray(a), (x, y))


def pca(z):
    h, w, c = z.shape
    mat = z.reshape(-1, c)
    mu = mat.mean(0)
    _, _, vt = np.linalg.svd(mat - mu, full_matrices=False)
    v = vt[:3]
    score = (mat - mu) @ v.T
    for j in range(3):
        score[:, j] *= np.sign(v[j, np.argmax(abs(v[j]))])
    lo, hi = np.percentile(score, [2, 98], axis=0)
    return (np.clip((score - lo) / np.maximum(hi - lo, 1e-8), 0, 1) * 255).astype("uint8").reshape(h, w, 3)


def heat(x):
    return cv.applyColorMap(np.uint8(255 * np.clip(x, 0, 1)), cv.COLORMAP_INFERNO)[:, :, ::-1]


def atlas(key, rank):
    f, tr = load(key, "native")
    data = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf8"))
    row = next(r for r in data["rows"] if r["key"] == key)
    roi = row["auto"][rank]["box"]
    im = Image.new("RGB", (1640, 1438), BG)
    label(im, (40, 22), f"{key}   /   一次前向的空间特征", 38, INK, True)
    label(
        im,
        (42, 88),
        f"原生 960 × 672    ·    绿色框为自动候选 #{rank + 1}    ·    左图 PCA，右图为各位置与候选的余弦相似度",
        24,
        MUTED,
    )
    names = {
        "RGB": "像素块",
        "P": "输入投影＋位置",
        "L1": "第 1 层",
        "L2": "第 2 层",
        "L4": "第 4 层",
        "L8": "第 8 层",
        "L12": "第 12 层",
        "L16": "第 16 层 / 池化前",
        "Pool": "池化输出",
        "Slots": "视觉槽",
        "LM": "语言编码器空间输出",
    }
    for i, name in enumerate(["Original", *names]):
        col = i % 2
        x, y = 40 + col * 790, 146 + i // 2 * 200
        ImageDraw.Draw(im).rounded_rectangle((x, y, x + 770, y + 188), radius=12, fill=CARD)
        if i == 0:
            src = cv.resize(read(key), (280, 175), interpolation=cv.INTER_AREA)[:, :, ::-1]
            tile(im, x + 12, y + 7, src)
            k = 280 / 1280
            ImageDraw.Draw(im).rectangle(
                [x + 12 + roi[0] * k, y + 7 + roi[1] * k, x + 12 + roi[2] * k, y + 7 + roi[3] * k],
                outline=GREEN,
                width=2,
            )
            label(im, (x + 320, y + 15), "输入画面与锚点", 23, INK, True)
            label(im, (x + 320, y + 54), str(roi), 19, MUTED)
            label(im, (x + 320, y + 91), "余弦相似度  −1                  0                 1", 18, MUTED)
            tile(im, x + 430, y + 130, heat(np.tile(np.linspace(0, 1, 292), (16, 1))))
            continue
        a = f[name]
        v = region(f, name, [roi], tr)[0]
        sim = unit(a) @ v
        label(im, (x + 14, y + 16), name, 26, GREEN, True)
        label(im, (x + 14, y + 58), names[name], 17)
        label(im, (x + 14, y + 94), f"{a.shape[1]} × {a.shape[0]}", 19, MUTED)
        label(im, (x + 14, y + 127), f"{a.shape[2]} 维", 17, MUTED)
        for j, arr in enumerate([pca(a), heat(0.5 + 0.5 * sim)]):
            tile(im, x + 199 + j * 282, y + 3, cv.resize(arr, (260, 182), interpolation=cv.INTER_NEAREST))
    label(
        im,
        (42, 1362),
        "各层 PCA 独立拟合，第 2–98 百分位拉伸，颜色不可跨层比较。热图使用同一标尺，整幅发亮说明区分度低。",
        20,
        MUTED,
    )
    label(im, (42, 1395), "整体向量已经失去位置维度，见矩阵对照。输入图保留原比例，特征图包含模型灰色补边。", 20, MUTED)
    im.save(DEST / f"atlas-{key}.png")


def matrix():
    r = json.loads((RESULTS / "conditional.json").read_text(encoding="utf8"))["results"]["native"]
    im = Image.new("RGB", (1610, 1040), BG)
    label(im, (32, 22), "同一批区域，在网络的哪一步能和文字对齐？", 36, INK, True)
    label(
        im,
        (33, 83),
        "给定区域与 8 类英文词表    /    行为查询对象，列为候选    /    白框标最高分，绿色数字是正确数",
        22,
        MUTED,
    )
    labels = ["鱼群", "冰台", "企鹅", "山峰", "墨条", "电话", "地址", "验证"]
    for j, (k, arm, name) in enumerate(
        [
            ("L8", "prototype", "L8  首帧视觉原型"),
            ("L16", "prototype", "L16  首帧视觉原型"),
            ("LM", "prototype", "LM  首帧视觉原型"),
            ("L16", "en", "L16  直接比文字"),
            ("LM", "en", "LM  空间向量比文字"),
            ("Global", "en", "全局向量比文字"),
        ]
    ):
        d = r[k][arm]["later"]
        x = 37 + j % 3 * 520
        y = 138 + j // 3 * 412
        label(im, (x, y), name, 23, INK, True)
        label(im, (x + 347, y), f"{d['hits']} / 8", 24, GREEN)
        for i, l in enumerate(labels):
            label(im, (x + 61 + i * 43, y + 44), l, 16, MUTED)
            label(im, (x + 11, y + 77 + i * 39), l, 16, MUTED)
        for i, row in enumerate(d["scores"]):
            for b, s in enumerate(row):
                xx, yy = x + 55 + b * 43, y + 70 + i * 39
                box = (xx, yy, xx + 41, yy + 37)
                tint = np.array([26, 44, 62]) + np.clip((s + 0.05) / 1.05, 0, 1) * np.array([0, 119, 82])
                ImageDraw.Draw(im).rectangle(
                    box, fill=tuple(tint.astype(int)), outline=INK if d["top1"][i] == b else None, width=2
                )
                label(im, (xx + 3, yy + 9), f"{s:.2f}".replace("0.", ".") if s < 1 else "1", 15)
    label(
        im,
        (35, 985),
        "余弦分数越高，底色越亮。两个场景各自共享一个全局向量，因此右下出现重复行。样本来自旧实验，无法代表开放类别。",
        20,
        MUTED,
    )
    im.save(DEST / "matrix.png")


def cases():
    info = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf8"))
    ann = json.loads((HERE / "evaluation/labels.json").read_text(encoding="utf8"))
    im = Image.new("RGB", (1670, 1800), BG)
    label(im, (35, 24), "自动发现与命名的误差来自哪里？", 37, INK, True)
    label(
        im,
        (36, 87),
        "原生网格   /   同一套算法   /   15 个给定候选词   /   显示与独立核对集相关的目标，未标注候选省略",
        21,
        MUTED,
    )
    for j, key in enumerate(["A1-350", "A2-437", "E3-216", "B3-332", "B1-6", "A2-605"]):
        x, y = 37 + j % 2 * 820, 145 + j // 2 * 527
        scene, seq = key.split("-")
        r = next(v for v in info["rows"] if v["key"] == key)
        m = {o["id"]: o for o in r["matched"]["native"]}
        gold = next(v["objects"] for v in ann[scene] if int(v["file"][:5]) == int(seq))
        label(im, (x, y), key, 24, INK, True)
        label(
            im,
            (x + 200, y + 2),
            f"候选 {len(r['auto'])}     定位 {len(m)} / {len(gold)}     命名 {sum(o['top'] == o['label'] for o in m.values())} / {len(gold)}",
            20,
            MUTED,
        )
        tile(im, x, y + 45, cv.resize(read(key), (752, 470), interpolation=cv.INTER_AREA)[:, :, ::-1])
        for ob in gold:
            hit = m.get(ob["id"])
            box = hit["box"] if hit else ob["box"]
            color = BLUE if not hit else GREEN if hit["label"] == hit["top"] else RED
            l, t, r, b = [int(v * 752 / 1280) for v in box]
            d = ImageDraw.Draw(im)
            d.rectangle((x + l, y + 45 + t, x + r, y + 45 + b), outline=color, width=2)
            text = ob["label"] if color == GREEN else ob["label"] + (" > " + hit["top"] if hit else " ?")
            text_x = x + min(l, 752 - len(text) * 9 - 8)
            text_y = y + 45 + max(1, t - 23)
            d.rectangle((text_x, text_y, text_x + len(text) * 9 + 6, text_y + 22), fill=BG)
            label(im, (text_x + 3, text_y), text, 15, color, True)
    for i, (msg, color) in enumerate([("正确命名", GREEN), ("实际类别 > 错误首选", RED), ("漏检，画出标注框", BLUE)]):
        label(im, (40 + i * 475, 1740), msg, 22, color, True)
    im.save(DEST / "cases.png")


if __name__ == "__main__":
    atlas("A2-437", 1)
    atlas("E3-216", 0)
    atlas("A1-350", 1)
    atlas("B3-332", 31)
    atlas("B1-6", 0)
    matrix()
    cases()
