# Latent Object Probe · 端侧对象表征实验

[研究报告](../../specs/13-adaptive/research/latent-object-representation/README.md) · [逐层图谱](results/figures/layers.png) · [离线交互查询](results/explore.html) · [全部数表](results/tables.md) · [权重核查](results/weights.json)

**从 GitHub 下载时，建议先取[专题 ZIP](latent-object-probe.zip)，解压到空目录。** 包内按项目相对路径保留 18 个同级实验依赖与对照记录，含逐文件 SHA-256 清单。可直接查看图表、运行第 1 节检查，或在准备好权重后运行合成实验。包内有用于说明结果的画面和热图，原始连续录屏与权重另存于本机。第 2 节的帧核对、第 3 节的完整复跑和第 4 节的时序复跑需要原始输入。第 5 节说明如何在本机创建包含原始帧的私有包。

本目录不改模型文件和产品策略。入口面向 Windows、Python 3.13.13、CPU ONNX Runtime。完整视觉路径使用可核验同权的 WorldSeek 发布图加出口。小网格、随机塔和截断为研究改图。只有特意运行 `perf/coload.py --active` 才访问项目本地 Qwen。所有主实验推理和评分可离线完成，不用生成式模型作评委，不需要进入游戏或访问桌面状态。

## 1　先看现成结果

`results/explore.html` 内嵌查询图、热图与数值，直接在浏览器中打开。源文件 `viewer.html` 是模板。九个预设查询加五个对照，源点按 1280×800 原图指定。可在图块、文本与不同层之间切换。所有已保存结果的单元测试、表格和时序日志检查无需权重、桌面或原始帧。下文命令从项目根目录或本地复现包解压后的根目录执行。

```powershell
$b = "benchmarks\latent_object_probe"
$tmp = "$PWD\.scratch\latent-object-probe"
$py = "$tmp\isolated\Scripts\python.exe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:OMP_NUM_THREADS = "1"
$env:PYTHONPATH = ""
$env:LATENT_TMP = $tmp
$env:SONIC_PRO_LAB = "$env:TEMP\sky-sonic-pro-probe"
$env:LATENT_FRAMES = "$tmp\replay\train"
if (-not (Test-Path -LiteralPath $py)) {
    uv venv --python 3.13 "$tmp\isolated"
    uv pip install --python $py -r "$b\requirements.txt"
}
& $py -B -m pytest -p no:cacheprovider -q $b
& $py -B "$b\perf\check.py" --devices "benchmarks\sonic_spatial\results"
& $py -B "$b\replay.py" tables
```

也可用 Python 的 `venv` 与 `pip install -r` 装进独立环境。`tables` 只用标准库，重新生成该结果目录的 `tables.md`。原始 JSON 仍是复核依据。测试检查分数并列、格子索引和灰边、排除查询实例、重叠多标签、一对一匹配、岭回归两种形式、整场景哈希与随机塔初始化、按开发集选层、全部截断出口、交互页数值、时序反转与不可辨身份等。耗时数据不作为断言阈值。

## 2　输入和权重

- [游戏输入清单](results/inputs.json)锁定 188 张已采集 Arena JPEG 与 A1、E3 两份 `frames.json`。原始输入来自 `%TEMP%\sky-arena-study-1229\train` 和 `.scratch\arena-edge\penguin-study\refined`。本机另有不入库的快照 `.scratch\latent-object-probe\replay\{train,refined}`。仅从 Git 得到脚本而没有录屏时，可做合成实验和检查已有数表。不要以另一段同名视频替代精确复现。
- [核查记录](results/audit.json)固定引用的 `benchmarks/sonic_temporal` 编码器、投影、`arena_edge/layers/early.py`、`sonic_spatial` 原标签、候选算法与外部检测缓存。本实验没有重新训练或启动 YOLOE，重算时使用原逐帧预测并复核输入哈希。[像素算法复跑](results/pixel-rerun.json)保留另一个源码版本的逐帧预测摘要。初始全图特征还复用了 19 份旧缓存，8 张重叠帧检查的最大绝对差 2.98×10⁻⁸。新复现一律从图像生成，不调用 `reuse.py`。
- [assets.ps1](assets.ps1)先复用固定版 Pro 和 WorldSeek，再检查 lowbit、决策头与 DINOv2-S/14 INT8。仅缺少文件时才下载。已有文件哈希不对即中止。`verify_weights.py` 比对原始权重、位置格、低位矩阵、投影与可选的头。下载和安装依赖需要网络，推理阶段不向外发送图片或提示词。文件版本、来源和哈希见[来源研究](../../specs/13-adaptive/research/latent-object-representation/evidence.md)及 [real.json](results/real.json)。

```powershell
# 仅在本机尚无快照且原始目录仍可用时执行
if (-not (Test-Path -LiteralPath "$tmp\replay")) {
    & $py -B "$b\snapshot.py" "$tmp\replay"
}
& $py -B "$b\replay.py" check
if ($LASTEXITCODE) { throw "Replay inputs do not match" }
& "$b\assets.ps1"
& $py -B "$b\verify_weights.py"
# 需要比较 Pro 发布头或做共载时再运行这两行
& "$b\perf\assets.ps1"
& $py -B "$b\verify_weights.py" --heads-onnx "$tmp\perf\onnx\heads.onnx"
```

`check` 核对清单全部文件、27 帧 128 个旧目标、五帧 60 个训练框和主实验用到的实帧与变换帧 BGR 指纹。若快照不在默认位置，`check`、`full` 和 `score` 支持 `--frames D:\your-replay`，该目录下应直接有 `train` 和 `refined`。低级脚本可设置 `SPATIAL_FRAMES`、`PENGUIN_FRAMES`。图表默认读取微软雅黑字体，可覆盖 `LATENT_FONT`、`LATENT_BOLD`。性能与时序附图采用 Windows 环境。

在本机新建独立 Python 环境安装依赖，核查 1,291 个张量与两版决策头，重新编码 S22，所有输出与原始缓存的[最大绝对差](results/isolated-check.json)均为 0。另从已存时序特征与帧快照重算 `motion.json`，字节一致。没有在第二台电脑上重跑整套前向或共载。

## 3　重提特征和评分

```powershell
# 两种入口按需择一。full 已含 synth
& $py -B "$b\replay.py" synth --out "$tmp\synthetic-output" --threads 5
& $py -B "$b\replay.py" full --out "$tmp\full-output" --threads 5
```

`synth` 无需原始帧，运行 32 个场景的五个实验组（已训练塔、三种随机初始化、DINO），输出 `probes.json` 和 `choice.json`。`full` 会先对所有实帧和附加输入做前向，再跑合成、图表、自动发现、文字、偏移和 17 个深度的截断计时。`depth.py` 固定六线程，`attention.py` 三线程，其余提取使用传入线程数。顺序执行，任何子进程失败立即停止。不会自动启用本地 Qwen、重压共载或抓屏。

- 为避免混入旧结果，提取指向一个空的 `--out`，不覆盖随附实测。`LATENT_TMP` 下的同名特征会重算覆盖。要保留首次结果，请在执行前另设 `$env:LATENT_TMP="$tmp\second-cache"`，用 `assets.ps1 -Scratch $env:LATENT_TMP` 准备独立的 DINO 文件，并给 `full` 传原快照的 `--frames "$tmp\replay"`。不要在同一缓存并行提取。已有实验缓存与复现环境约 8.4 GiB，另加原资产。若重提全套实帧中间层，预留 12 GiB 以上临时空间较稳妥。
- 中断时可单跑 `extract.py real --threads 5` 以及 `extract.py real --extra --threads 5`。`dino` 同样有额外批次。`randreal` 仅跑诊断所需真图，`syn/rand/rand2/rand3/dinosyn` 为合成组。直接运行子脚本前设置 `LATENT_OUT`、`SPATIAL_FRAMES` 和 `PENGUIN_FRAMES`，否则默认写入本目录的 `results` 并读取初始录像目录。
- 若所有实验特征与提取日志仍在，`replay.py score --out "$tmp\full-output"` 可重做评分、绘图与计时。它仍会执行粗注意力和截断计时。`replay.py tables --out "$tmp\full-output"` 只重排结果。附录中相对文档链接按项目原始目录设计。
- `real.json`、`syn.json` 等保存输入哈希、算子版本、原图哈希、形状、耗时和重建误差。`.npy` 缓存保存每个原始张量，不入库。完整原图一次取多层，末端 LM 另跑一次。随机化只在内存里执行。固定种子能检查重复性，浮点后端、驱动、近似特征分解和系统竞争可能影响近似并列与时延。

| 脚本 | 主要产物 |
|---|---|
| [measure.py](measure.py)、[plates.py](plates.py)、[explorer.py](explorer.py) | `layers`、`query`、`dino-query`、PCA、范数、内外格直方图和查询网页 |
| [discover.py](discover.py)、[attention.py](attention.py)、[alternatives.py](alternatives.py)、[audit.py](audit.py) | 先生成无人工提示的匿名候选，再计算每帧匹配、漏检、分组和预算敏感性 |
| [scenes_probe.py](scenes_probe.py)、[probes.py](probes.py) | 合成掩膜、线性探针、打乱标签、MLP、邻域和回归、样本量消融 |
| [grounding.py](grounding.py)、[localize.py](localize.py)、[refine.py](refine.py) | 给框分类与拒答、稠密定位、文字热图、位置基线、网格上限与逐框预测 |
| [compare.py](compare.py)、[depth.py](depth.py)、[tables.py](tables.py) | 探针与失败例、实际截断成本、全量数表 |

## 4　身份、预测与共载独立运行

复现时序可重用上面的局部环境和输入快照。训练小预测器时只用冻结特征和已知合成指令。时序缓存需要单独提取。

```powershell
$dst = Join-Path $tmp ([guid]::NewGuid().ToString())
foreach ($script in "extract","evaluate","crops","forecast","evidence") {
    & $py -B "$b\motion\$script.py" --frames $env:LATENT_FRAMES --assets $env:SONIC_PRO_LAB --cache "$dst\features" --out $dst
    if ($LASTEXITCODE) { throw "$script failed" }
}
```

[时序协议](../../specs/13-adaptive/research/latent-object-representation/motion.md)记录真实序号、遮挡先验和留出集。[性能协议](../../specs/13-adaptive/research/latent-object-representation/perf.md)列出单图、局部、多目标、缓存与可选共载的完整命令。在隔离环境中可沿用上面的 `$py` 与 `$env:LATENT_FRAMES`，不需要重新设置 `PYTHONPATH`。共载依赖原工程的 `scripts/local_llama.py`、已经运行的项目 Qwen 本机服务和 Pro 两张图，仅在明确要生成压力时执行。`perf/check.py` 只检查留存记录，不会触发推理。

## 5　离线复核包

`kit.py` 将本目录、专题文档、主实验需要的同级脚本与标签、检测器缓存、指定的 GPU 记录、190 个输入文件和 `sha256.json` 写到用户本机的新 ZIP。解压到空目录后从根目录运行第 1 节。不会打包模型、虚拟环境、原始中间张量、Qwen 服务、密钥或整个工作区。历史研究链接仍以原项目为准。此包含原始游戏画面，仅用于本机研究，未上传或发布。

```powershell
& $py -B "$b\kit.py" "$tmp\latent-probe-kit.zip"
```
