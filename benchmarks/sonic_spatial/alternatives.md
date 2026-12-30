# 替代视觉模型能接手哪一步

**选型建议**　要检验“整帧只编码一次，自动给出多个区域与名称”，优先加入 YOLOE-11s 的免提示分割版作为外部对照。它有通用词表，适合测无人工候选时的命名能力。要检验“完全不给类别，区域本身能否分得开”，优先加入 DINOv2-S/14，与 Sonic 共享分组和评分代码。若候选定位已经合格、主要问题是局部向量与文本不对齐，先用现有本地编码器做区域蒸馏。三条路径各自回答一个问题。

本篇是基于原始论文、代码和模型卡的调研。下表中的网络规格来自上游，容量和分辨率换算为理论值。本篇未运行表中模型，不能给出它们在本机的速度排名或游戏成绩。实际 Sonic 路径见[主报告](README.md)。本轮另用[固定 365 类的 YOLOE 检测图](external/README.md)做了端侧实测，与下表免提示分割版的词表和输出不同。

## 候选与限制

| 模型及公开依据 | 接手的工作 | 仍须解决的问题与许可核对 |
|---|---|---|
| [DINOv2 论文](https://arxiv.org/abs/2304.07193)与[官方模型表](https://github.com/facebookresearch/dinov2) | 蒸馏版 ViT-S/14 约 21M 参数。取[384 维空间特征](https://huggingface.co/facebook/dinov2-small/blob/main/config.json)，比较相邻块边界、实例分组、跨位置原型检索 | 标准小型视觉主干不含文本分类器。需独立分组算法，两个相似物可能被合并。常规 DINOv2 代码和权重为 Apache-2.0，医学模型另查 |
| [DINOv3 论文](https://arxiv.org/abs/2508.10104)与[官方模型表](https://github.com/facebookresearch/dinov3) | ViT-S/16 约 21M 参数。Gram anchoring 针对密集表示在长训练中的退化，适合同网格边界对照 | [模型卡](https://huggingface.co/facebook/dinov3-vits16-pretrain-lvd1689m)列明在 224² 下有 196 个空间 token，需移除 CLS 和 4 个寄存器。小主干仍需区域命名途径。权重有访问条件，采用独立 [DINOv3 License](https://github.com/facebookresearch/dinov3/blob/main/LICENSE.md) |
| [YOLOE 论文](https://arxiv.org/abs/2503.07465)与[官方推理说明](https://docs.ultralytics.com/models/yoloe/) | `yoloe-11s-seg-pf.pt` 同轮预测框、实例掩膜和名称。无需为本局提供词表或样例，内置 4,585 个名称 | 只能从内建类别中选择。未知图标可能被错误命名，任务角色仍由本地语言与时序证据判断。[研究代码](https://github.com/THU-MIG/yoloe)标为 AGPL-3.0，Ultralytics 所发实现和模型另核[厂商授权说明](https://www.ultralytics.com/license) |
| [MobileCLIP 论文](https://arxiv.org/abs/2311.17049)与[官方模型表](https://github.com/apple-aiml-research/ml-mobileclip) | S0 的图像塔与文本塔分别约 11.4M、42.4M。可先缓存文本，只复核少数新区域 | 图文检索仍需候选词。移动设备速度不能换算成本机 CPU 延迟。[代码](https://github.com/apple-aiml-research/ml-mobileclip/blob/main/LICENSE)为 MIT，[权重条款](https://github.com/apple-aiml-research/ml-mobileclip/blob/main/LICENSE_MODELS)明确限定非商业研究并排除产品开发。在现有条款下不选作产品权重或蒸馏教师 |
| [SigLIP](https://arxiv.org/abs/2303.15343)和 [SigLIP 2](https://arxiv.org/abs/2502.14786) | 前者用图文配对 sigmoid 损失。后者新增自蒸馏、掩码预测与描述训练，并报告多语和定位提升。优先用第二代 B/16 测中英检索和区域蒸馏教师，论文给出的 B 级视觉塔约 86M | 两代的整图分数都要与 ROI 分数分开校准。固定 224² 版有 14×14 块，保留比例的 NaFlex 是另一个变体。[一代](https://huggingface.co/google/siglip-base-patch16-224)及[二代](https://huggingface.co/google/siglip2-base-patch16-224)指定权重卡均标 Apache-2.0 |
| [TinyCLIP 论文](https://arxiv.org/abs/2309.12314)与[8M/16-Text-3M 模型卡](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M) | 用小型蒸馏模型测低成本区域复核。[视觉配置](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/blob/main/config.json)为 224²、16 像素块、256 维隐藏层。模型卡报 2.0 G MACs、ImageNet Top-1 为 41.1% | 名称中的 8M 和 3M 不能直接估算运行内存，[完整 safetensors](https://huggingface.co/wkcn/TinyCLIP-ViT-8M-16-Text-3M-YFCC15M/tree/main)约 93.8 MB。中文、小图标、拒答均待测。该卡标 MIT |
| [FastSAM 论文](https://arxiv.org/abs/2306.12156)与[官方实现](https://github.com/CASIA-LMC-Lab/FastSAM) | FastSAM-s 可全图生成匿名实例掩膜，适合在同一候选上限下与连通区域比较 | 文本提示模式另用 CLIP，需另记视觉调用次数和成本。README 的模型段写 Apache-2.0，所链接的 [LICENSE](https://github.com/CASIA-LMC-Lab/FastSAM/blob/main/LICENSE) 实为 AGPL-3.0。发布前须分别核对实现、依赖和选用的权重来源 |
| [MobileSAM 论文](https://arxiv.org/abs/2306.14289)与[官方实现](https://github.com/ChaoningZhang/MobileSAM) | 约 5M 的 TinyViT 图像编码器可在同帧多次提示间共享。最适合对少量自动框或点做轮廓细化 | 提示采样、掩膜解码、去重和命名都应计入总耗时。官方约 12 ms 是单 GPU 编解码示例，全图密集采样的消耗须重测。仓库标 Apache-2.0 |
| [Grounding DINO 论文](https://arxiv.org/abs/2303.05499)与[推理接口](https://github.com/IDEA-Research/GroundingDINO) | 支持仅 CPU，输入图像与文字，默认输出 900 个候选框及词相关分数。用 Qwen 从当时可见指令或 OCR 中提出短语，按需查找漏项 | 依赖短语，漏掉指令外对象的风险高。计算需含文字编码、融合、筛选和去重。[Tiny 权重卡](https://huggingface.co/IDEA-Research/grounding-dino-tiny)和仓库均标 Apache-2.0 |

上表的许可列仅记录上游标注及冲突。打包前按实际版本核对依赖、权重、再分发与训练用途。离线部署要随包固化权重哈希、分词器、预处理和词表，断网空缓存重启验证。缺件时关闭相应能力，保留匿名区域和已知运动，禁止回退到远程服务。

**本机资产边界**　本次只读查看用户目录下的 Hugging Face、Torch Hub、CLIP、配置的 HF_HOME 和 ModelScope 缓存，以及当前项目可访问的模型文件名。未定位到上表候选的现成权重。发现 `~/.cache/clip/ViT-L-14.pt` 共 932,768,134 字节及 Hugging Face 目录的分词文件。单凭文件名和大小不能确认完整性，若作教师可先按 [OpenAI 加载器内的校验值](https://github.com/openai/CLIP/blob/main/clip/clip.py)核对 SHA-256。缓存检查没有覆盖整机，本节未下载或加载上述权重。

## 怎样判断该换哪一段

### 先区分空间欠采样与特征缺陷

按[本轮预处理](tower.py)将 1280×800 整帧等比缩到 192×144 画布，有效图像为 192×120。16 像素块在含补边画布上只有 12×9，完整内部格覆盖原图约 107×107 像素，3×3 池化后仅 4×3。改用 480×288 画布后，内部格仍覆盖原图约 44×44 像素，池化后约 133×133。相邻两个小物体若落在同一格内，按面积加权池化并归一化可能得到相同方向。插值能平滑边界，但无法凭空增加独立观测。可计算有多少真实框共享相同的主导格，单独报告这部分的识别率。

为比较主干本身，试验可固定 24×15 的空间网格。DINOv2-S/14 用 336×210，DINOv3-S/16 和 Sonic 用 384×240，三者沿用 16∶10 的原始纵横比。各图先验证可改尺寸及位置编码，再比较相同候选。另在相同时间预算下允许各自选择分辨率。前者比较表示，后者比较产品收益。以 DINOv2 的 384 维 FP32 为例，单层空间输出约 540 KiB，Sonic 的 768 维对应约 1,080 KiB，均不含权重、注意力缓存和工作区。部署时只保留胜出的层。

### 再区分发现、语义与身份

1. **发现**　无任何类别和框。将同一空间图后接邻域相似度分组，并与 RGB 边界、[TokenCut](https://arxiv.org/abs/2202.11539) 的归一化图割、[MaskCut](https://arxiv.org/abs/2301.11320) 的多对象掩膜思路对照。两篇论文使用自监督特征，迁移到 Sonic 仍是假设。评分用标注与前 32 个候选一对一匹配，分别报 IoU ≥ 0.5 召回、重复框、漏掉的小目标及合并相似物的次数。未穷尽标注时，未匹配候选不能直接算误报。
2. **命名**　分别统计无词聚类、通用固定词表、运行时指令生成词、人工类别和人工框五种条件。对无词聚类用同类与异类成对区分能力，计入同帧异物和跨场景同类。对命名用“正确定位且名称正确”的联合召回、未知类错误接受率和拒答率。不能只在找到的框上算准确率。内置词表覆盖率须独立报告。
3. **身份**　所有主干共享运动预测和一对一关联。依次比较只用运动、加 RGB 外观、加深层特征。按同类交叉、静止、遮挡恢复、滚动和布局突变分别报身份切换、丢轨和重新确认时间。视觉完全相同、遮挡后身份无法由屏幕确定时，保留群组和歧义。不得把类别匹配直接当作身份恢复。

### 检验一次编码的区域蒸馏

[RegionCLIP](https://arxiv.org/abs/2112.09106)报告整图文预训练迁移到框级识别存在偏差。[CLIPSelf](https://arxiv.org/abs/2310.01403)用局部裁片的图级向量监督整图特征中的区域表示。两者为试验提供依据，无法预先保证 Sonic 的中间层可直接与文本比较。

建议先做低成本分支。开发集只用自动候选，对每个区域采集全图中间层的面积加权向量 `x`，另用相同本地完整编码器对该裁片计算归一化向量 `y`。拟合带 L2 正则的线性映射 `W` 使 `XW` 接近 `Y`，正则强度和层号只在开发会话选择。测试期丢弃裁片编码器，整帧只执行一次视觉前向，对所有候选批量计算 `normalize(XW)`，再与该教师配套的文本或原型比较。教师向量只用于学习，评分仍需独立标注。若换了教师，文本塔必须一起换。

先测未经训练的直接余弦、打乱区域配对的映射、真实配对映射与逐框完整重编码四组，最后一组单列额外计算。若映射只在近邻帧有效，或同格异物依旧混淆，则转向更细网格或独立检测器。若裁片教师本身就认错，蒸馏很可能沿用错误，优先替换教师或保留未知。

## 接入与撤回条件

沿用[连续帧接口](../../src/freefall/perception/stream.py)，为每次识别绑定来源、代次、采集序号、采集与完成毫秒、图像坐标、模型和词表版本。迟到结果只能回填历史，当前对象须经新帧重新关联。Qwen3.8-4B 解释任务与关系，SonicDecision Pro 选择候选意图。所有动作仍须通过既有执行器检查。

| 目标与时间预算 | 先试的分工 | 撤回或改线依据 |
|---|---|---|
| 30–60 Hz 变化，16.7–33.3 ms | [原有 RGB 监测](../../src/freefall/perception/visual_change.py)持续工作，语义模型不阻塞采集 | 共载导致漏采或瞬时事件漏检，先降低后台并发与刷新率，记录损失 |
| 15–30 Hz 位置，33.3–66.7 ms | 运动与局部外观负责中间帧。语义关键帧只在歧义时纠偏 | 身份切换未减少且时延增加，关掉深层重识别。断流或布局改变重建基线 |
| 5–10 Hz 语义，100–200 ms | 整帧编码与批量区域头。急需指令内漏项时异步调用文字定位 | 按源帧到可消费状态的整条记录统计 P50、P95、P99 和实际新结果频率。缓存沿用不算新识别。即便 5 Hz 也可能超过旧包 150 ms 有效期，须重核 |

在同一台机器以相同线程和共载条件比较 FP32、裁剪到选中层、INT8 三种配置。[ONNX Runtime 量化指南](https://onnxruntime.ai/docs/performance/model-optimizations/quantization.html)建议先对 Transformer 试动态量化，对 CNN 试静态量化。尺度校准只能用开发集。同步记录冷启、工作集峰值、线程、CPU 时间、GPU 占用、超时丢弃、准确性与并发语言模型退化。每层相似度的误差必须复查到最终对象选择，量化后的模型单独校准拒答门槛。

**换模型的判据**　冻结所有可调项后，按完整新会话和未见软件留出。沿用[原方案的候选目标](../../specs/13-adaptive/research/semantic-perception-plan.md)，先看前 32 个候选能否覆盖至少 90% 的关键对象。再比较同一未知类误接受上限下的联合召回和身份切换，按会话配对报告差值。若定位提升却未改善联合召回，保留原主干并检查命名。若联合召回改善但超时增多，将该模型限制在低频复核。只有同时改善按时正确率、且不破坏共载时的采集与追踪，才建议替换默认路径。上述门槛为试验设计，最终游戏得分须另测。
