"""Render failures as well as successes from exact saved outputs."""

from lab import np, OUT, HERE, load, read_json
from plates import frame, screen, label, rect, write, Image, ImageDraw, FG, MINT, GOLD, BLUE, RED, TONE
from annotations import prior
from discover import match
from scenes_probe import TRAIN, targets, TEST, draw
from probes import scale, ridge, apply


def discovery():
    ann = prior()
    proposals = read_json(OUT / "proposals.json")
    detector = read_json(HERE.parent / "sonic_spatial/external/results.json")
    attn = read_json(OUT / "attention.json")
    for r in detector["frames"]:
        key = r["scene"] + "-" + str(int(r["file"][:-4]))
        proposals[key]["det"] = [v["box"] for v in r["pred"]]
    im = frame(
        1560,
        1428,
        "不给查询点的整帧发现   /   同一画面上的匿名框",
        "绿色为一对一命中，粉色虚线为漏掉的标注，浅蓝为其余候选。只标了部分对象，蓝框不能直接计为误报。每格下方为命中 / 标注和实际候选数。",
    )
    cols = ["L4/graph", "L8/kmeans", "DINO/spectral", "attn", "det"]
    for j, name in enumerate(
        ["L4  ·  邻接", "L8  ·  K-Means", "DINO  ·  谱聚类", "注意力传播  ·  小图", "YOLOE  ·  有监督对照"]
    ):
        label(im, 91 + j * 293, 122, name, 17, MINT, True)
    for i, key in enumerate(["A1-350", "A2-385", "B3-308", "E3-180", "B1-6"]):
        y = 161 + i * 240
        label(im, 18, y + 15, key[:2], 20, FG, True)
        label(im, 18, y + 48, key[3:], 16, TONE)
        bb = [v["box"] for v in ann[key]]
        for j, m in enumerate(cols):
            pred = proposals[key][m] if m != "attn" else attn[key]["pred"]
            hits = match(bb, pred)
            a = screen(key, 280)
            for b in pred:
                rect(a, b, BLUE, 1)
            for _, k, _ in hits:
                rect(a, pred[k], MINT, 3)
            for k, b in enumerate(bb):
                if k not in {i for i, _, _ in hits}:
                    left, top, right, bot = np.rint(np.array(b) * 280 / 1280).astype(int)
                    g = ImageDraw.Draw(a)
                    for u in (left, right):
                        for v in range(top, bot, 6):
                            g.line((u, v, u, min(bot, v + 3)), fill=RED, width=2)
                    for v in (top, bot):
                        for u in range(left, right, 6):
                            g.line((u, v, min(right, u + 3), v), fill=RED, width=2)
            x = 91 + 293 * j
            im.paste(a, (x, y))
            label(im, x, y + 185, f"{len(hits)} / {len(bb)}      {len(pred)} 框", 17, TONE)
    label(
        im,
        30,
        1368,
        "全屏像素输入，IoU ≥ 0.50。A2 的鱼按鱼群评估。YOLOE 用已保存的低阈值结果，注意力传播用 384 × 240 改图。",
        18,
        GOLD,
    )
    write(im, "discovery.png")


def segment():
    r = read_json(OUT / "probes.json")
    key = read_json(OUT / "choice.json")["layer"]
    arms = [("syn", "RGB"), ("rand", key), ("syn", key), ("dinosyn", "DINO")]
    im = frame(
        1540,
        1170,
        "冻结骨干   /   用同一套线性读出预测每个图块",
        "左图为合成测试场景。亮色代表预测类别，深色为背景。训练、选层、测试分别使用不同布局、颜色和画法。橙色曲线显示三次随机初始化的均值。",
    )
    drawplot = ImageDraw.Draw(im)
    for t in (0, 0.2, 0.4, 0.6, 0.8):
        y = 457 - 355 * t
        drawplot.line((97, y, 1490, y), fill="#314363", width=1)
        label(im, 37, y - 9, f"{t:.1f}", 17, TONE)
    for i in range(16):
        label(im, 102 + 91 * i, 476, f"L{i + 1}", 16, TONE)
    for arms2, col in [(["syn"], MINT), (["rand", "rand2", "rand3"], GOLD)]:
        row = []
        for k in range(16):
            m = np.mean([r[a][f"L{k + 1}"]["test"]["fg_miou"] for a in arms2])
            x, y = 115 + 91 * k, 457 - 355 * m
            row.append((x, y))
            drawplot.ellipse((x - 5, y - 5, x + 5, y + 5), fill=col)
        drawplot.line(row, fill=col, width=4)
    label(im, 100, 122, "前景 mIoU", 18)
    label(im, 290, 122, "已训练的 WorldSeek", 18, MINT, True)
    label(im, 582, 122, "随机骨干", 18, GOLD, True)
    label(im, 970, 122, f"按开发集选择 {key}，测试结果仅作比较", 18, BLUE, True)
    for i, k in enumerate(
        ["测试画面", "图块真值", "RGB", f"随机种子 71  ·  {key}", f"WorldSeek  ·  {key}", "DINOv2-S"]
    ):
        label(im, 32 + i * 248, 527, k, 18, FG, True)
    indices = [TEST.start, TEST.start + 4, TEST.stop - 1]
    labels = np.stack([targets(i)[0] for i in TRAIN]).ravel()
    colors = np.uint8([[37, 48, 68], [255, 171, 66], [206, 128, 238], [93, 199, 247], [74, 226, 159]])

    def tile(a, j, i):
        block = Image.fromarray(colors[a]).resize((240, 150), Image.Resampling.NEAREST)
        im.paste(block, (32 + j * 248, 570 + i * 173))

    for i, n in enumerate(indices):
        im.paste(Image.fromarray(draw(n)[0][:, :, ::-1]).resize((240, 150)), (32, 570 + i * 173))
        tile(targets(n)[0], 1, i)
    for j, (arm, k) in enumerate(arms):
        x = np.vstack([load("S" + str(i), k, arm).reshape(360, -1) for i in TRAIN])
        mu = x.mean(0)
        model = ridge(scale(x, mu), np.eye(5, dtype=np.float32)[labels])
        for i, n in enumerate(indices):
            a = load("S" + str(n), k, arm)
            tile(apply(scale(a, mu), model).argmax(2), j + 2, i)
    for i, n in enumerate(["背景与椭圆", "鱼", "杯子", "星形", "企鹅"]):
        x = 35 + i * 216
        drawplot.rectangle((x, 1103, x + 22, 1125), fill=tuple(int(v) for v in colors[i]))
        label(im, x + 36, 1103, n, 17, TONE)
    label(im, 1087, 1103, "测试图 S22、S26、S31", 17, TONE)
    write(im, "probe.png")


def cases():
    r = read_json(OUT / "refine.json")
    im = frame(
        1480,
        875,
        "从分类分数到实际框   /   错误会在哪里出现",
        "训练用另一段 A2 的五张图。蓝色为冰岸，绿色为企鹅，黄色为鱼，粉色为按钮。全部框均来自模型，未按真值筛选。第二行加了三处近色椭圆。",
    )
    for j, model in enumerate(["real/L4", "real/L12", "dino/DINO"]):
        at = 32 + j * 480
        label(im, at, 129, model, 21, MINT, True)
        for i, k in enumerate(["R-523", "R-0x"]):
            pic = screen(k, 450)
            y = 172 + i * 338
            p = r[model]["frames"][k]
            for word, b in p["pred"]:
                rect(pic, b, {"fish": GOLD, "penguin": MINT, "ice platform": BLUE, "button": RED}[word], 2)
            im.paste(pic, (at, y))
            if i == 0:
                n, m, b = np.sum(list(p["score"].values()), axis=0)
                cap = f"第五关   {n}/{m} 命中   ·   {b} 框"
            else:
                cap = f"干扰图   {sum(word == 'fish' for word, _ in p['pred'])} 个鱼框"
            label(im, at, y + 294, cap, 17, TONE)
    write(im, "errors.png")


if __name__ == "__main__":
    discovery()
    segment()
    cases()
