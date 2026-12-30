"""Derive report tables solely from the saved artifacts. No weights, captures or network."""

import json
import os
from pathlib import Path
from statistics import mean

OUT = Path(os.environ.get("LATENT_OUT", Path(__file__).resolve().parent / "results"))


def read(name):
    return json.loads((OUT / (name + ".json")).read_bytes())


def pct(a, q):
    seq = sorted(a)
    v = (len(seq) - 1) * q
    i = int(v)
    return (1 - v + i) * seq[i] + (v - i) * seq[min(i + 1, len(seq) - 1)]


def build():
    s = [
        "# 数值附录",
        "",
        "表格由 [tables.py](../tables.py) 从原始 JSON 汇总。保留失败、未知样例和不带类别的候选。层名、注释范围、非独立性和数据切分见[总报告](../../../specs/13-adaptive/research/latent-object-representation/README.md)。",
        "",
    ]

    def row(*cells):
        s.append("| " + " | ".join(f"{x:.3f}" if isinstance(x, float) else str(x) for x in cells) + " |")

    def head(caption, note, fields):
        s.extend(["", "## " + caption, "", note, ""])
        names = fields.split()
        row(*names)
        row("---", *(["---:"] * (len(names) - 1)))

    def triplet(a):
        return " / ".join(f"{n:.3f}" for n in a)

    a = read("layers")
    head(
        "单帧特征统计",
        "R-0。均值、标准差和范数覆盖整个输出，PCA 对去灰边后的空间点拟合。有效秩用协方差特征值归一后的 Shannon 熵取指数。Global 没有空间轴。",
        "层 形状 MiB 均值 标准差 范数P01/50/99 有效秩 PC1 PC3 PC10",
    )
    for k, v in a.items():
        row(
            k,
            "×".join(map(str, v["shape"])),
            v["bytes"] / 2**20,
            v["mean"],
            v["std"],
            triplet(v["norm_q"]),
            *[v.get(f, "—") for f in ["effective_rank", "pc1", "pc3", "pc10"]],
        )
    head(
        "位置和相似度",
        "空白图、场景两列为各通道空间方差均值的平方根。原位、补偿列为右移 128、上移 64 原图像素前后对应余弦。纹理为块内 RGB 各通道标准差均值与范数的秩相关。框边界用相邻单位向量距离检索人工框标签变更。末四列是余弦中位数，按格对计，框外含未标物体。",
        "层 空白图 场景 原位 补偿 纹理 框边界AP 边界占比 同框 同类异框 异类 框外",
    )
    for k, v in a.items():
        if k == "Global":
            continue
        row(
            k,
            v["blank_spatial_rms"],
            v["scene_spatial_rms"],
            v["translation"]["same_xy"],
            v["translation"]["same_content"],
            v["texture_norm_spearman"],
            v["box_edge_ap"],
            v["edge_prior"],
            *[z["q10_50_90"][1] for z in v["pairs"].values()],
        )
    q = read("query")
    d = read("dino-query")
    text = read("text")
    head(
        "九个样例在目标帧的 AP",
        "每格以实际得分排名，分数相同成组计。前九列对应九个固定样例。中心化是两幅图分别减空间均值后的余弦。末两列用纯文本直接匹配源帧和目标帧，共 18 次。",
        "层 鱼 企鹅 冰岸 冰锥 杯 球 卡 按钮 文本 平均 命中/9 中心化 文本AP 命中/18",
    )
    for k in [*q[0]["layers"], "DINO"]:
        rows = [v["layers"][k] for v in (d if k == "DINO" else q)[:9]]
        vals = [r["ap"] for r in rows]
        row(
            k,
            *vals,
            mean(vals),
            sum(v["top"] for v in rows),
            mean(v["centered_ap"] for v in rows),
            mean(v["ap"] for v in text[k]) if k in text else "—",
            sum(v["top"] for v in text[k]) if k in text else "—",
        )
    p = read("probes")
    head(
        "合成布局留出",
        "每行训练 16 张图。验证 6 张，测试 10 张。随机骨干同深度三种子。边界用中心化后图块间差异，不经探针。给掩膜的最近邻和原型为 40 个对象的条件准确率，左右列为 60 对的命中数。",
        "层 开发mIoU 测试mIoU 随机均值 打乱均值 边界AP 最近邻 原型 左右/60 训练ms 推理P50/95/99毫秒",
    )
    for k, v in [*p["syn"].items(), ("DINO", p["dinosyn"]["DINO"])]:
        row(
            k,
            v["dev"]["fg_miou"],
            v["test"]["fg_miou"],
            mean(p[arm][k]["test"]["fg_miou"] for arm in ["rand", "rand2", "rand3"]) if k in p["rand"] else "—",
            mean(v["shuffle"]),
            v["boundary_ap"],
            v["oracle_nn"],
            v["oracle_proto"],
            v["lr_of_60"],
            v["fit_ms"],
            triplet(v["ms"]),
        )
    head(
        "额外解码器",
        "沿用同一测试集和输入。检测给出输出框数、IoU 达标数、定位和类别均对数，真值 40。耗时只算头，检测含筛框，推理 31 次。",
        "模型 头 参数 训练ms 推理P50/95/99毫秒 前景mIoU 输出/命中/同类",
    )
    for arm in ["syn", "rand", "dinosyn"]:
        for k, v in p[arm].items():
            for h in ["mlp", "seg", "det"]:
                if h in v:
                    z = v[h]
                    row(
                        arm + "/" + k,
                        h,
                        z["params"],
                        z["fit_ms"],
                        triplet(z["ms"]),
                        z.get("test", {}).get("fg_miou", "—"),
                        " / ".join(map(str, z["proposed_hit_named"])) if h == "det" else "—",
                    )
    head(
        "无需人工点的候选覆盖",
        "主集 27 帧。最多 32 框，IoU ≥ 0.5，一对一。小目标面积小于 4096。末列在另一录像人工单鱼框上核对。YOLOE 使用监督训练，另列已有缓存。",
        "模型和方法 开发/108 B1/20 总数/128 候选数 Top8命中 小目标/17 鱼群/10 单鱼/13",
    )
    for k, u in read("discovery").items():
        r = u["totals"]
        row(
            k,
            r["dev"][0],
            r["B1"][0],
            r["all"][0],
            r["all"][2],
            r["all"][3],
            r["small"][0],
            r["class_fish"][0],
            sum(v[0] for n, v in r.items() if n.startswith("R-")) if not k.startswith("YOLO") else "—",
        )
    if (OUT / "audit.json").exists():
        for key, values in read("audit")["methods"].items():
            row(key, *("—" if v is None else v for v in values))
    head(
        "真实图块与区域",
        "五张 A2 训练图，另一次录屏第五关两帧。稠密头以全图格为输入。三种定位用给框训练原型扫描全图。给框分类评估 18 个已知对象，末列为联合分差 ≥ 0.05 时 12 个其他对象被误收的数量。",
        "层 稠密AP 去按钮AP 打乱AP 稠密参数 视觉定位 对齐定位 联合定位 给框最近邻 给框原型 给框线性 直接文本 对齐文本 联合 误收/12",
    )
    for k, z in read("grounding").items():
        r = z["dense"]["scores"]
        row(
            k,
            mean(i["ap"] for i in r),
            mean(i["ap"] for i in r if i["word"] != "button"),
            mean(i["shuffle_ap"] for i in r),
            z["dense"]["params"],
            *[mean(i[m]["ap"] for i in z["grounding"]) for m in ["proto", "aligned", "joint"]],
            *[
                z["methods"].get(m, {}).get("correct", "—")
                for m in ["nearest", "proto", "linear", "direct", "aligned", "joint"]
            ],
            z["methods"]["joint"]["false_accept"],
        )
    head(
        "从高分格到有类别的候选框",
        "追加实验，按训练集内 F1 自定各类阈值。前两列为格子连通域，随后是偏移回归头。负例只数 4 张无鱼和企鹅的画面中的这两类预测。耗时含归一化、打分、回归、抑制，不含编码。",
        "层 格框命中/18 格框数 回归命中/18 回归框数 鱼/7 企鹅/2 冰岸/5 按钮/4 负例误框 参数 训练ms 推理P50/95/99毫秒",
    )
    for k, z in read("refine").items():
        v = z["frames"]

        def tally(method, idx, name=None, v=v):
            return sum(q[idx] for i in ["R-477", "R-523"] for w, q in v[i][method].items() if name is None or w == name)

        row(
            k,
            tally("same_threshold_grid", 0),
            tally("same_threshold_grid", 2),
            tally("score", 0),
            tally("score", 2),
            *[tally("score", 0, w) for w in ["fish", "penguin", "ice platform", "button"]],
            sum(
                1
                for n, frame in v.items()
                if not n.startswith("R-")
                for w, box in frame["pred"]
                if w in ("fish", "penguin")
            )
            if len(v) > 3
            else "—",
            z["params"],
            z["fit_ms"],
            triplet(z["per_image_ms"]),
        )
    head(
        "提取期视觉图执行时间",
        "每组排除第一次，仍受其他实验和内存压力影响。只取图运行时间。WorldSeek 同时取多层，DINO 只取末层。",
        "路径 画布 样本 线程 P50/95/99毫秒 进程峰值MiB",
    )
    for k in ["real", "dino", "syn", "dinosyn"]:
        log = read(k)
        ms = [v["vision_ms"] for v in log["rows"].values()][1:]
        row(
            k,
            "×".join(map(str, log["size"])),
            len(ms),
            log["threads"],
            triplet([pct(ms, q) for q in [0.5, 0.95, 0.99]]),
            max(v["peak_mib"] for v in log["rows"].values()),
        )
    if (OUT / "depth.json").exists():
        head(
            "逐层截断成本",
            "A2-230，改图 192×144，6 线程 CPU。各深度单独进程，先一次验证，再计时 16 次。只测图执行。进程峰值包括构图和载入，不能解读为单层激活开销。顺序随机，机器有其他负载，不能相邻行相减估计增量。",
            "截断位置 图大小MiB 输出KiB 进程峰值MiB 计时后RSS_MiB 对多输出最大差 P50/95/99毫秒",
        )
        dep = read("depth")["rows"]
        for i in range(17):
            v = dep[str(i)]
            row(
                "P" if i == 0 else "L" + str(i),
                v["graph_bytes"] / 2**20,
                v["output_bytes"] / 1024,
                v["peak_mib"],
                v["rss_mib"],
                f"{v['max_error']:.3g}",
                triplet(v["p50_p95_p99"]),
            )
    return "\n".join(s) + "\n"


if __name__ == "__main__":
    (OUT / "tables.md").write_text(build(), encoding="utf-8")
