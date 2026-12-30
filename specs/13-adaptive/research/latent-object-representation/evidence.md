# 从决策路由追到视觉权重

**这次核实了 Pro 所用的 WorldSeek 权重与原始桌面导出图的对应关系。** 这些权重没有给出可直接读取的对象清单、持续身份或动作条件下的下一帧。公开材料最支持的假设是图像及图文相似度排序。局部语义、可分离性和时间预测要分别检验。

## 1. 决策模型在预测什么

[SonicDecision 的架构说明](https://github.com/agentex-ai/SonicDecision/blob/main/docs/guide/architecture.md)称其为 Pure JEPA。按[源码中的路由和评分](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/python/sonicdecision.py#L164-L227)与本机原版 `heads.onnx` 拆开看，普通菜单路径可写成以下步骤。

1. 每项候选编码成单位向量，堆为 `Z_C[K,768]`。计算菜单均值并归一化，与训练域原型比较。这个门控依据**菜单**判断是否熟悉，整幅图有没有鱼不会直接改变门控值。
2. 对请求向量 `z_x`，熟悉域使用残差专家产生 `q`，陌生域沿用归一化的请求向量。公开 ONNX 图并列计算专家，按原型相似度选择一路或回退。它没有接收带时间戳的对象轨迹或动作序列。
3. 外层计算 `softmax(q @ Z_C.T / τ)`。本机 Pro 的 `manifest.json` 给出 `gate_thr=0.9`、`T_opt=1.265`、`effective_tau=0.06325`、`escalation_threshold=0.6`。这些数值校准的是给定菜单的选择，不能拿来给空间热图阈值、未知对象置信度或遮挡恢复背书。

[项目 README](https://github.com/agentex-ai/SonicDecision)说明冻结底座、域内专家训练和温度校准。此次核对的发布源码有推理逻辑，未找到能复现专家训练的完整目标、训练脚本与逐步日志。可以确认设计目标及出分函数，无法凭 softmax 反推训练必定仅用交叉熵，或断言它做过遮挡图块预测。即使绕过专家，零样本分支也能给候选排序。

### 版本间有三个会改变实验解释的差异

| 核验对象 | 本机所见 | 影响 |
|---|---|---|
| [Pro 发布包](https://huggingface.co/agentex-ai/SonicDecision-Pro/tree/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797) 与 [Python 客户端](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/python/sonicdecision.py#L123-L163) | 本地清单把标量平铺，客户端在初始化时索引 `routing`、`calibration`、`long_context` 等嵌套字段。客户端要求外部提供编码器 | 这份清单直接交给该客户端会缺字段。没有 ONNX 头时，路由函数走 `q=sx` 分支 |
| [决策头文件](https://huggingface.co/agentex-ai/SonicDecision-Pro/tree/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797/onnx) 与 [调用处](https://github.com/agentex-ai/SonicDecision/blob/main/sdk/python/sonicdecision.py#L198-L227) | `heads.safetensors` 有 108 个张量，含六域原型及 Wino 分支。`heads.onnx` 收 `zx,z_menu`，返回 `z_pred,route,sims`。五个门控原型转 FP16 后逐值匹配前五行 ag_news、dair、banking77、massive、ragtruth，缺 fin。客户端却送 `sx,mu_c`，并按预测向量、相似度、索引的顺序解包 | 手工连接原版 ONNX 可以测这五路的成本。不能混称六专家完全等价、原生 SDK 已跑通，也没有比较两种格式的所有专家数值 |
| [演示的视觉初始化](https://github.com/agentex-ai/SonicDecision/blob/main/space/app.py#L390-L396)和[视频入口](https://github.com/agentex-ai/SonicDecision/blob/main/space/app.py#L750-L776) | 图片与视频入口选择 Nano，调用[至多四帧的平均归一化](https://github.com/agentex-ai/SonicDecision/blob/main/space/app.py#L536-L586)，关闭专家 | 不能用这里的 DINOv2 桥解释 Pro 视觉塔。对所有帧做相同编码后求均值会丢掉先后关系。此前[倒序实测](../../../../benchmarks/sonic_temporal/README.md)也观察到该限制 |

结论限定于所列文件。发布包、SDK 和演示可能独立更新。本机 `sdk/python/sonicdecision.py`、`space/app.py` 的 SHA-256 分别为 `dcfc359603f9df1019f3b0ef4a23d24454e3ae47f59b5bf80be022891d23e6e6` 和 `c2af553b6b554475526232eccd739f5adc864f297698e7241f67d5b12e0b9c39`。GitHub 链接指向可更新的 main。Pro 的 Hugging Face 页面在本轮网页工具中未直接打开，版本、文件结构与门控差异依据本地下载和哈希复核。

## 2. 视觉塔从哪里来

**Gemma 4 → EmbeddingGemma 2 → WorldSeek-Embedding-Mini → Pro。** 每段都可能改变特征，最后一段可作逐张量核验。

- [EmbeddingGemma 2 技术报告的训练部分](https://arxiv.org/html/2610.37364v1)说明，视觉编码器由较小的 Gemma 4 视觉塔初始化，在两个多模态阶段继续训练。共享主干改为双向注意力，多模态预微调使用蒸馏，末期微调转向对比损失并加入表示正则化。这个上游模型用过视频数据，不能由此断定蒸馏后的单图导出获得了有序状态转移能力。
- [WorldSeek 论文第 3–5 节](https://arxiv.org/html/2612.28382v1#S3)和[模型卡](https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini)说明，保留图文结构，去掉音频分支。前向使用混合 3/4 位权重。早期有原模型自蒸馏、余弦和四个视觉层等的特征匹配，此后主要结合对比学习和教师的批内相似度分布蒸馏。教师包括 WeMM-Embedding-9B、Qwen3-VL-Embedding-8B，部分阶段还有 EmbeddingGemma 2。末期合并主权重再量化。这里的“关系”主要指不同训练样本在检索中的相对排序，不能直接当作图中 A 在 B 左边这样的对象关系。
- [第 4 节](https://arxiv.org/html/2612.28382v1#S4)明确说明视频素材只采三帧，未以时序视频理解为训练或评测目标。现有桌面视觉图单次接受一幅画面。[第 6 节与表 4](https://arxiv.org/html/2612.28382v1#S6)按任务提供的候选计算 Hit@1。即使名称是 grounding，也不能推为无框自动发现。四项 grounding 均值为 74.1，原模型公开值为 77.4，论文按同设置重测原模型为 70.7。换参照会改变结论的方向。这里没有用他们的总体均值代替本地小目标定位。
- [Pro 架构](https://github.com/agentex-ai/SonicDecision/blob/main/docs/guide/architecture.md)和本机清单都将 Pro 指向 WorldSeek。Nano 和 Ultra 另配的 DINOv2 路径不在这条权重链里。Pro 上额外发布的领域决策头工作在编码后的请求与候选上，读取视觉中间层时不会经过这些头。

## 3. 本机复核到什么程度

[静态校验程序](../../../../benchmarks/latent_object_probe/verify_weights.py)复用[早期校验](../../../../benchmarks/sonic_temporal/encoder.py)，再将 Pro 张量映射到未改动的 [WorldSeek 桌面导出](https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini/tree/dea71c89f8cd0282741d2ec969cda93edcd31aa9/WorldSeek-Embedding-Mini-ONNX)。逐项对权重，未运行模型。结果如下。

| 对比 | 实际覆盖及结果 |
|---|---|
| 两份 Pro SafeTensors 与基座完整 SafeTensors | 1,193 + 98 = 1,291，键名、形状、类型与各张量内容摘要均相等。另核对两份 `config.json` 文件字节一致 |
| 视觉权重分布 | `vision_bridge` 中的 98 项是 16×6 个归一化权重和两个线性投影，共 2,068,480 字节。其余视觉线性层与两张位置表的量化码、尺度和零点放在 `backbone`，占 77,617,152 字节。合计 **79,685,632 字节，约 75.99 MiB**，不含文件头、激活和运行时。只载入标称约 1.98 MiB 的桥无法执行视觉塔 |
| 量化线性层 | 视觉 112 个，来源 3 位 30 个、4 位 82 个。文本 217 个，分别为 54、163。桌面 `MatMulNBits` 用 4 位容器、每组 128 个数。原始 3 位量化码按低位在前解开后与容器值逐码相同，4 位码、尺度、零点也全相等 |
| 稠密参数和词表 | 比较投影矩阵的转置、归一化增益、共享后的层标量、词表及 24 个特殊行。加上量化参数，**1,285 个完整来源张量**在两张桌面图与 `native-embedding.bin` 中可逐项对应。比较按数值精确相等，允许格式转换 |
| 另 6 项位置张量 | `q330` 与 `q331` 各含码、尺度、零点。分别反量化并舍入 BF16 后，用 FP32 相加，得到的 60 列 × 42 行位置张量逐值匹配图内常量。未用行没有对应的图内输出。本图 280 个池化行各覆盖不重叠的 3×3 区域，每格权重 1/9，全部核过 |

这些检查确认了视觉塔的数据来源。算子舍入、运行时优化和原生预处理仍会产生差异，端到端推理等价性需要另测。小网格、随机权重、额外输出和截断路径都要明确标成实验改图。其他团队复核应把“原图与插桩图的最终值是否一致”和“权重是否匹配”分别报告。

### 一帧的空间索引与计算依赖

以下按[官方桌面入口](https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini/blob/dea71c89f8cd0282741d2ec969cda93edcd31aa9/WorldSeek-Embedding-Mini-ONNX/embed.py)、原图节点和[论文附录 A](https://arxiv.org/html/2612.28382v1#A1)核对。省略批次维，层号从 1 开始。[本轮提取程序](../../../../benchmarks/latent_object_probe/extract.py)用同一组节点导出空间特征。

| 观察点 | 标准尺寸 | 可以解释的含义及限制 |
|---|---|---|
| `RGB` | 42×60×768 | 双三次等比例缩入 960×672，灰色 128 居中填充。按行优先，块内像素为 16×16×3，缩放至 [0,1]。1280×800 画面缩为 960×600，上下各补 36。行列从 0 计，第 r 行 c 列中心回到输入图约为 `((16c+8)/0.75, (16r+8-36)/0.75)`，应单列或排除填充区 |
| `Proj`、`P` | 各 42×60×768 | `Proj = (2 RGB − 1) W`，`P = Proj + E_x(c) + E_y(r)`。前者是局部线性变换。后者在相同纹理上也可分出坐标。同位置作差可消去加性位置项 |
| `L1 … L16` | 各 42×60×768 | 第 k 个块输出为 `/layers.{k-1}/Add_1_output_0`。每层 12 头，每头 64 维，全图自注意力叠加二维轴向 RoPE，再经门控前馈和残差。第一块起远处变化就可能影响此格。格点是输出索引，不能把感受野限在原图的 16×16。视觉塔没有 CLS 词元或独立的对象槽。`L16` 即池化前输出 |
| `Pool`、`Slots` | 14×20×768，14×20×512 | `/pooler/MatMul_output_0` 是 3×3 均值。图内再乘 √768，做无增益的 RMS 归一化，ε 为 10⁻⁶，然后乘 768×512 投影并除以 √512，得到 `visual_slots`。此处行列仍对应画布上的 48×48 区域，不能与 768 维文本向量直接点积 |
| `LM` | 14×20×768 | 序列由 BOS、可选文字、图像起始、280 个被替换的占位、图像结束、EOS 构成。纯图为 284 个词元。共享 24 层编码器宽 512，使用注意力、前馈和 PLE 分支。取最终 512→768 投影中对应图像的 280 行可重排成图，已混入上下文 |
| `Global` | 768 | 带有效位掩码求所有有效词元投影的均值，含特殊符号，最后 L2 归一化。该接口支持图文比较，直接空间索引到此结束。`embed.py` 对输入序列设桌面上限 1,024，不能从 Pro 标称 256K 推得本路径已支持对应长度或保留视频记忆 |

一个空间图 `2520×768` 在 FP32 下约 7.38 MiB。同时保存 16 个残差块约 118.1 MiB。若显式保留单层全部 12 头的注意力矩阵，则约需 `12×2520²×4 = 304,819,200` 字节，约 290.7 MiB。这是张量存储预算，实际实现可以分块或融合，不能把它当实测峰值。灰色填充参与视觉图计算，评价阶段去掉填充中心不能撤回已经传播到可见区的影响。

### 复验命令和可选文件

在项目根运行。依赖 Python 3.11+、NumPy、Pillow、ONNX 与 ONNX Runtime。默认把 `$env:TEMP\sky-sonic-pro-probe` 当作根，也接受 `--assets` 或 `SONIC_PRO_LAB`。脚本不下载文件。

1. 根目录需 [Pro 的 backbone 和 vision_bridge](https://huggingface.co/agentex-ai/SonicDecision-Pro/tree/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797)。保留 [WorldSeek 固定版](https://huggingface.co/WorldSeek-AI/WorldSeek-Embedding-Mini/tree/dea71c89f8cd0282741d2ec969cda93edcd31aa9) 的子目录结构。`WorldSeek-Embedding-Mini` 下放 `model.safetensors` 和 `lowbit.json`，`WorldSeek-Embedding-Mini-ONNX` 下放两个 desktop 图、`desktop-text-native34.weights`、`native-embedding.bin`、`tokenizer.json.xz`、`embed.py`。后两件也参加基线文件哈希核验。
2. 可选的 [heads.safetensors](https://huggingface.co/agentex-ai/SonicDecision-Pro/resolve/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797/heads.safetensors) 放根目录，存在时检查其摘要并读取训练领域名称。不提供也能校验整个视觉及文本编码器。另有原版 [heads.onnx](https://huggingface.co/agentex-ai/SonicDecision-Pro/resolve/d9ec6c7cefe9834c339ddf73f3cc7a6b9550f797/onnx/heads.onnx) 时显式传路径。两者都在才比较五行域原型。共载试验用的 [assets.ps1](../../../../benchmarks/latent_object_probe/perf/assets.ps1) 会额外准备另一个决策骨干，仅校验时不需要它。

```powershell
$env:PYTHONPATH = "$env:TEMP\sky-sonic-pro-probe\extra;$env:PYTHONPATH"
$check = 'benchmarks\latent_object_probe\verify_weights.py'
& .\.venv\Scripts\python.exe -B $check

# optional
$head = '.scratch\latent-object-probe\perf\onnx\heads.onnx'
if (Test-Path -LiteralPath $head) {
    & .\.venv\Scripts\python.exe -B $check --heads-onnx $head
}
```

本轮实际运行以上两种形式，另对没有 SafeTensors 头和两个头均缺失的分支做了函数检查。成功返回 JSON，缺失的可选项为 `null`，显式指定的缺失路径或摘要不匹配会报错。`config.json`、`manifest.json`、SDK 源码及论文的检查独立于此脚本。

## 4. 文献提供的对照和反例

表中右栏给出可以推翻假设的检查，不能当作本机实验成绩。引用论文和实现用于确定方法边界。只有本专题另行提供原始结果的路径才算实际运行。

### 三种不同的预测目标

| 训练或推理目标 | 适用证据 | 不能跳过的检查 |
|---|---|---|
| 请求匹配候选 | [SonicDecision](https://github.com/agentex-ai/SonicDecision/blob/main/docs/guide/architecture.md)在菜单空间给选择分数 | 没有候选、目标完全消失时是否仍给确定答案。去掉菜单后能否输出位置要另测 |
| 从图像上下文恢复其他区域的隐特征 | [I-JEPA](https://arxiv.org/abs/2301.08243)和[代码](https://github.com/facebookresearch/ijepa)以同图中目标块为监督，掩码及上下文尺度影响学到的内容 | 用独立位置和外观检验能否跨块推断。此训练本身不要求维持时间顺序或对象编号 |
| 从视频上下文估计特征并扩展到动作条件 | [V-JEPA](https://arxiv.org/abs/2404.08471)及[实现](https://github.com/facebookresearch/jepa)把监督延伸到视频。[V-JEPA 2](https://arxiv.org/abs/2506.09985)及[实现](https://github.com/facebookresearch/vjepa2)将无动作预训练与 V-JEPA 2-AC 的机器人轨迹后训练分开 | 允许看到后文的遮挡补全不同于纯因果外推。做下一帧预测时禁用未来帧选区、未来身份与未来光流。在相同可见历史上比较保持、恒速和历史光流外推，再拿乱序动作、错误动作作反例 |

例如对象连续两次向右，第三次停住。给定第三张图求哪个菜单最像，只评分类。遮去第三张图上的目标区域再恢复，仍可能靠第三张图的背景。只给前两帧、动作和时差再外推第三帧，才触及这里的未来预测。若动作没有变化或不记录，不能再称已测动作效应。

### 如何判断视觉特征里有没有对象

| 研究线索 | 迁移到这次实验及失败判据 |
|---|---|
| [DINO](https://arxiv.org/abs/2104.14294)及[实现](https://github.com/facebookresearch/dino)，[直接使用 ViT 稠密描述符](https://arxiv.org/abs/2112.05814) | 自监督 ViT 中观察到前景、部件对应和逐层位置偏好。应对同位置异物、同物换位置、同色装饰和计分图标分别排名。只能找回同色或原位置时，削弱类别解释 |
| [DINOv2](https://arxiv.org/abs/2304.07193)及[代码与小模型](https://github.com/facebookresearch/dinov2)，[DINOv3](https://arxiv.org/html/2508.10104v1#S4)及[实现](https://github.com/facebookresearch/dinov3) | DINOv3 用 Gram anchoring 约束空间相似度退化。全局分类变好时局部对应仍可能变差。逐层独立评价局部查询、线性可分性、边界和无提示发现，不强求同一层取胜 |
| [ViT 带寄存器的研究](https://arxiv.org/abs/2309.16588)，[Attention Rollout](https://arxiv.org/abs/2005.00928) | 大范数还可能来自低信息背景，单头注意力也不等于前景。此图没有 CLS，若人为选择某一行作注意力传播起点，要算有引导。全图聚合则应对低纹理、纯色和填充边缘做负例 |
| [LOST](https://arxiv.org/abs/2109.14279)及[种子扩张代码](https://github.com/valeoai/LOST/blob/master/object_discovery.py) | 从相似图低度节点开始，扩张后取种子所在连通域。低度节点也可能是文字或孤立角标。统计种子落在目标、装饰、空白的比例，保留错选 |
| [TokenCut](https://arxiv.org/abs/2202.11539)及[归一化割实现](https://github.com/YangtaoWANG95/TokenCut/blob/master/object_discovery.py) | 构造阈值亲和图，解 `(D−A)v=λDv`，用第二小特征向量二分并选种子连通域。原实现去掉输入的 CLS，Pro 网格不能盲删左上格。自然图显著主物体假设容易把游戏中的天空与地面分成两块 |
| [MaskCut 与 CutLER](https://arxiv.org/abs/2301.11320)及[代码](https://github.com/facebookresearch/CutLER/blob/main/maskcut/maskcut.py) | 掩去已发现区域再割图可产生多个伪掩码，训练检测器是另一步。固定迭代次数不代表模型估计了对象数。需报告同类粘连、重复框和无物体时的误报 |
| [STEGO](https://arxiv.org/abs/2203.08414)及[实现](https://github.com/mhamilton723/STEGO)，[Slot Attention](https://arxiv.org/abs/2006.15055)，[DINOSAUR](https://arxiv.org/abs/2209.14860) | 训练紧凑语义特征、用竞争槽分配部件、重建冻结特征是三种可补充的学习机制。有训练的发现方法须另列。固定槽数量、类别连通域和实例 ID 三者不能互换 |
| [线性探针](https://arxiv.org/abs/1610.01644)与[控制任务](https://aclanthology.org/D19-1275/) | 冻结骨干，固定标签预算、样本、读出容量和正则化选择程序。打乱训练标签、随机同构骨干、RGB、坐标都是不同的反例。语言学控制任务的思路可借鉴，简单打乱单点标签不能完全排除探针记忆同一素材。若换视频后优势消失，只能说原场景可读 |
| [TAP-Vid](https://arxiv.org/abs/2211.03726)与[重现后跟踪指标](https://arxiv.org/abs/2604.10582) | 单点追踪给定了目标。分开报告可见时的位置、遮挡判别和重现后首次重关联。完全相同物体被完全遮住后，交换与不交换可产生相同像素历史。即使预测得分很高，仍要保留多种身份假设 |

残差输出、注意力 key 和注意力权重是不同特征。用残差重写低度种子或割图时，应标明为算法变体。对 2,520 格计算全连接 FP32 相似矩阵需约 24.2 MiB，稠密特征分解更贵。可先以局部相邻边结合少量跨区近邻近似，记录新增的跨对象连接和断裂。若稀疏化漏掉小物体，就不能只报告速度。

### 图文定位和端侧替代路线

| 方法 | 成本或证据方面要检验的差异 |
|---|---|
| [DenseCLIP](https://arxiv.org/abs/2112.01518)及[代码](https://github.com/raoyongming/DenseCLIP) | 它为稠密预测利用像素与文本的匹配和上下文提示。先比较 Pro 的 `Lk`、`Pool`、`LM` 直接匹配，再试配对数据学投影。若仅投影后改善，证明可学对齐，仍需去掉类别词或换未训练类别排除闭集分类器 |
| [SigLIP](https://arxiv.org/abs/2303.15343)、[SigLIP 2](https://arxiv.org/abs/2502.14786)及[研究代码](https://github.com/google-research/big_vision) | 图文对的 sigmoid 训练可做全局对照。第二代还结合自蒸馏、掩码预测等目标，更适合检验稠密定位。两者的公开检索分数都不能替代全图无框定位 |
| [MobileCLIP](https://arxiv.org/abs/2311.17049)及[代码](https://github.com/apple-aiml-research/ml-mobileclip) | 可测候选裁片和低频图文重排。若候选来自外部检测器，必须另报候选召回、每帧裁片数与总时延 |
| [MobileNetV3](https://arxiv.org/abs/1905.02244)、[TinyViT](https://arxiv.org/abs/2207.10666) | 作为更小的空间特征或蒸馏学生，需把跨图对应和边界保真纳入目标。只模仿最终图像向量没有直接约束每格的局部语义 |

本轮选择的独立空间对照是 [DINOv2-S/14 的社区 ONNX 导出](https://huggingface.co/onnx-community/dinov2-small/tree/8b1f705a3a7f6f062f6bdd21986c1583d3ef105d/onnx)。本机 `model_int8.onnx` 为 24,446,700 字节，SHA-256 为 `dfce54a839b491f395c516350ebb4a78f947e9170a6beac0f2bc5638e0f09d61`，有 12 个 Softmax，混用动态量化与浮点运算。`last_hidden_state` 去掉 CLS 后每格 384 维。[提取程序](../../../../benchmarks/latent_object_probe/extract.py)对标准画布用 840×588，使其与 960×672 的 Pro 一样输出 60×42 格。这样比较的是相同视野和格点数下两条实际可运行路径，输入像素数、训练数据、量化算子和特征维数仍不同。若在原维度上训练相同类别数的线性头，参数量也不同。要单独归因预训练收益，应优先看同构随机骨干，并把跨模型比较表述为部署候选对照。

最终分工应回到[官方非阻塞任务](https://github.com/MiG-NJU/MiniSkydive/blob/main/skydive-arena/README.zh-CN.md)和[项目连续帧约定](../continuous-vision/CONTRACT.md)。单图发现可以异步刷新候选，低延迟分支保留时刻、位置和不确定度。先检验新候选能否在证据过期前减少身份误接或遗漏，并计入重识别、排队以及与本地规划和路由共载的代价。若只有离线分数提高而这些错误没有下降，不足以更换运行时。
