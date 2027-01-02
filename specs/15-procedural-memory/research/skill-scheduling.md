# 非参数化图层的技能调度

Open-SkyDrive · T015 程序记忆专题　｜　文献调研与 Windows 验证建议　｜　2027-01-01

## 01 如何选出下一项技能

用户只说“预览从甲地到乙地的路线”。库里有“填路线”“预览路线”“提交行程”三个技能。预览在语义上最贴近目标，表单却可能还没通过校验。调度器此时该补参数、等校验、执行预览，还是停止？

> **建议先做一个能弃权的局部调度器。** 从目标效果反查缺少的前提，在当前可执行的候选中只选下一步。每次获得新证据后重新判断。已有完整且适用的已审程序，直接复用，保留执行前检查。

### 三个决定及其依据

| 决定 | 最有用的证据 | 对 T015 的含义 |
|---|---|---|
| 谁来选 | [反向查依赖 S07](https://aclanthology.org/2026.emnlp-main.2614.pdf#page=7) 与 [局部图 S10](https://arxiv.org/html/2609.09153v1) 都有对照实验 | 先用确定性规则缩小范围。模型只处理剩余语义歧义。 |
| 何时执行 | [技能边界 S01](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf#page=6)、[状态可行性 S02](https://say-can.github.io/) 与 [Windows 案例 S12](https://arxiv.org/html/2601.21123v2) | 相关性只能提出候选。执行还需要当前对象、前提、授权和核验能力。 |
| 怎样算选对 | [配对审计 S06](https://arxiv.org/html/2612.01715v1) 发现 57 对转好，同时有 23 对转差 | 按任务核对最终效果，同时追踪漏选、误选、拒选及已有成功的损失。 |

### 本项目最需要补的证据

T015 已能在目标和按钮明确时改选程序。存档中 24 条三段链全部完成，顺序由客户端给定。下一次实验应只交给系统**目标、允许的效果和当前事实**，比较它能否自主找到合法的下一步。详见第 02、10 节。

### 阅读路径

**02** 项目现状与复算　　**03–07** 启动、检索、图调度、跨端与失败证据<br>
**08–10** 路线预览推演、架构权衡与试验　　**11–13** 核算方法和 18 篇原文索引

调研范围为前台任务中的技能选择、调用和控制权交还。后台采集作业的资源调度另议。本报告没有改动运行代码，也没有新增桌面实测。

## 02 现有系统能做什么

核对版本为 `feat/procedural-memory-v1` 的 `c0d164d`。下列“组合”“规划”和“程序选择”来自三处不同入口，尚未接成一个跨目标调度器。

| 已有能力 | 当前做法 | 仍待解决 |
|---|---|---|
| 窗口技能 | [workflow.py](../../../scripts/screen_control/workflow.py#L109) 按别名与检索结果取至多 20 项，可提议顺序或接受显式流程 | 如何判断现场缺什么，怎样在中途改选 |
| 组合流程 | [engine.py](../../../scripts/composition/engine.py#L28) 编译受限能力图，至多 12 节点 | 可借用类型检查，尚不能直接调度任意 GUI 程序 |
| 程序记忆 | [online.py](../../../scripts/procedural_memory/online.py#L64) 接收已指定的配置、按钮和字段，选同效果程序，独立查守卫 | 谁从业务目标推导出该调用哪个配置和按钮 |

### 配对重算揭示了两种能力的互补性

[冻结验收](../topic-acceptance.md) 使用脚本操作隔离 Win32 窗口。00 沿用原字段顺序，10 仅启用程序及其等待前提，01 仅启用守卫，11 两者均开。按同一案例对齐四组，计数单位为完整任务。

| 任务 | 00 | 10 | 01 | 11 | 10 成、01 败 | 01 成、10 败 | 仅 11 成 |
|---|---:|---:|---:|---:|---:|---:|---:|
| 单窗 48 项 | 20 | 48 | 36 | 48 | 12 | 0 | 0 |
| 双目标 30 项 | 4 | 20 | 20 | 30 | 8 | 8 | 2 |
| 三段 24 项 | 1 | 11 | 17 | 24 | 5 | 11 | 2 |

双目标两种单开策略都成功 20 次，交集只有 12 项。整题固定一种单开策略，事后逐题挑选也只能覆盖 28/30。索引 1 和 10 中，10 组在 `filter` 提前调用，01 组在 `route` 失败。差异出现在不同阶段。**现有数据没有比较按阶段切换策略**，也不能证明单步必须同时依赖两种机制。

项目仍应独立查全适用守卫，使所有程序和后备路径受相同约束。这是执行层的安全要求。

> [三段实验](../../../benchmarks/procedural_memory/transfer.py#L32) 先随机抽有序三元组，再把前段已核验摘要传给下段。24/24 衡量给定顺序下的执行能力。直接隐藏这份随机顺序，会让任务缺少推理所需的业务依据。

## 03 何时把控制权交给一个技能

### 三个可以独立回答的问题

**技能何时开始和结束？** [Options S01](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf#page=6) 用启动集合、内部策略、终止条件描述跨多个时间步的行为。对应到 GUI，获准的表单程序可以自己处理有界等待和内部字段顺序。调度器只在入口、退出、失效及必要检查点重新决策，减少逐次点击调用模型的成本。

**眼下能否做成？** [SayCan S02](https://say-can.github.io/) 联合语言模型给出的任务相关性与状态相关的技能可行性。作者在机器人上报告选对序列 84%，执行成功 74%。桌面端可先用可验证条件实现这个分工。窗口已切换时，语义分再高也不能派发。

**拿不准怎么办？** [KnowNo S03](https://proceedings.mlr.press/v229/ren23a/ren23a.pdf) 用校准后的预测集合决定何时求助。项目可借鉴“补一次观察或澄清”的分支。只有一个候选仍须通过授权检查。没有同分布校准样本时，不能沿用论文的概率保证。

### 建议把技能描述补成一份可检验的契约

| 契约字段 | 路线预览示例 | 不满足时 |
|---|---|---|
| 效果、对象、允许的副作用 | 为本次起终点生成当前对象的预览，最多触发一次 | 排除订票、提交或不同对象 |
| 启动条件、输入来源 | 当前应用及版本匹配，起终点由本次请求提供 | 缺参数则问，状态未知则读 |
| 内部过程、控制权交还 | 按已审顺序填表，按需等待有效，失焦或超时退出 | 不在旧窗口上继续 |
| 成功证据、核验器 | 派发后新鲜读回与本次输入一致，出现预期结果 | 仅收到调用回执时不得宣告成功 |

> **控制权交还和成功需要分开记录。** 已完成、执行前受阻、已派发但结果未知都能结束本轮。只有独立核验出的事实可以让下一个依赖节点就绪。

非参数化指技能、适用条件、边及版本可独立存取和撤回。现有模型仍可帮助理解自然语言，新增业务技能无需先修改模型权重。这是本报告对设计范围的界定。

## 04 哪些技能值得送进候选集

### 先把“找得到”和“用得上”分开测

[Liu 等 S04](https://arxiv.org/html/2610.18522v1) 固定 SkillsBench 的 82 道题与正确技能，改变干扰项数量。三个主模型各跑三次。下表是其附录表 17–19 的汇总结果。Pass@3 表示至多三次中有一次通过。

| 策略与干扰项 | 正确技能加载召回 | 完全没有加载 | Pass@3 |
|---|---:|---:|---:|
| 隐式选择，无干扰 | 73.6% | 9.3% | 51.6% |
| 隐式选择，增加 1,000 项 | 27.4% | 51.6% | 38.6% |
| 混合预选，增加 1,000 项 | 67.1% | 9.1% | 52.8% |

只让模型选、不要求执行时，千项干扰下的选中召回为 73.9%。这个数不能填进“加载召回”一列。模型有时能绕过缺失技能完成任务，仅看任务通过率会漏掉路由退化。

### 命中一个相关项，仍可能漏掉必要组合

[Wang 等 S05](https://arxiv.org/pdf/2606.03565v5#page=9) 用主题相近却不宜加入组合的样本训练重排器。对比表 7 的 C 与 E，Recall@10 从 91.08% 降至 89.94%，而所需的多项技能全部进入对应前几位的比例从 29.50% 升至 33.27%。这是合成查询上的排序实验，无法证明系统会在危险时拒绝行动。

### 技能可用，仍有任务退化

[Jiang 等 S06](https://arxiv.org/html/2612.01715v1) 在 87 题、4 种模型、每条件 3 次的 2,088 次运行上，以多数结果形成 348 对。开放技能后通过率从 32.2% 到 42.0%。57 对由败转成，23 对由成转败，268 对不变。平均提升掩盖了既有能力损失。

> **建议为每次决定保留六类事件。** 进入候选 → 选中 → 读取版本 → 通过本次检查 → 实际派发 → 效果核验。程序已在本地时可以合并物理读取，但统计仍要分清“选中”和“执行”。只保留获准的最小标识与原因码。

## 05 从目标回查依赖，按就绪状态执行

**图里有两类方向。** 事实从生产者流向消费者。检索时，从缺少的效果反向查谁能提供它。执行时，从当前输入已满足的生产者开始。把“经常一起出现”直接当成“必须先执行”，会让同名技能或偶然顺序变成错误依赖。

### 依赖的方向会改变检索结果

[Graph-of-Skills S07](https://aclanthology.org/2026.emnlp-main.2614.pdf#page=7) 用词法和语义线索找到起点，再用允许反向传播的个性化 PageRank 找上游。下表并列两项实验，每行只宜横向比较。

| 同行内的对照 | 考虑反向依赖 | 无图传播 | 仅正向 |
|---|---:|---:|---:|
| 1,000 技能，GPT-5.2 Codex 平均奖励 | 34.4 | 29.3 | 25.3 |
| 200 技能，同预算依赖对共同召回 | 0.654 | 0.481 | 0.362 |

第二行固定 87 条查询、前 8 名及字符预算，平均三次建图。简单一跳也只有 0.481。第一行考虑反向依赖时平均消耗 138 万 token，无图为 89 万。更高奖励有成本，不能直接推断小目录加图也划算。

### 检索图、执行图和模型上下文各有用途

- **长期检索图**保留依赖、冲突与特化。[SkillDAG S08](https://aclanthology.org/2026.findings-emnlp.1022.pdf#page=8) 在 ALFWorld 的 140 回合中，平面检索成功 87 次，冻结类型图 89 次，叠加回合后编辑 94 次。应单测边的增益。
- **单次执行图**只含本次可证的依赖。[GraSP S09](https://arxiv.org/pdf/2604.17870v2#page=6) 在 ALFWorld 已见集上，完整方案得分 80.6，去掉 DAG 为 76.8，改全局重规划为 77.4。只修复受影响部分的前提是旧结果仍然有效。
- **模型上下文**只需展示当前相关节点。[Procedural Graphs S10](https://arxiv.org/html/2609.09153v1) 在 ALFWorld 固定子集上，无图成功率 72.58%，整图生成指导 54.48%，局部生成指导 81.53%。同文的对话任务中整图却有收益。

> 检索图可以有环。一次执行只展开有界、无环的前提链。若缺失前提互相依赖，报告冲突并停止扩展。守卫和授权独立求值，不能被候选数量截断。

## 06 哪些证据适用于 Windows

### 最接近本项目的电脑操作实验

[CUA-Skill S12](https://arxiv.org/html/2601.21123v2) 对每个查询从词法与向量通道各取前 5 项并合并，再根据当前界面、执行历史和参数是否齐备重排。其 Windows Agent Arena 结果中，GPT-5 无技能为 34.64%，启用整套技能系统为 50.26%。另报的 57.5% 是三次择优。整套对照无法分离双路检索的贡献。

当前 T015 有已审配置、槽位和确定性执行器。可以先比较别名检索与效果索引。若漏选主要来自口语改写，再加向量召回。同一按钮无法区分业务对象时，应补观察与身份绑定。

### 完整模板和原子技能应各有入口

[SPEM S11](https://arxiv.org/html/2610.26995v2) 在 ALFWorld 开发集 140 回合上，GPT-5.2-Codex 的模板命中率为 60.71%，命中后成功率为 85.88%，其余 39.29% 走回退。另一次把成功轨迹的正确图直接交回原题的重跑，只能说明给对模板后能节省步骤。该系统还训练了图神经网络，不能把总收益全算给外部记忆。

### 跨端共用目标语义，各端自己证明能力

| 平台 | 能借鉴的证据 | 本项目建议 |
|---|---|---|
| Windows | S12 有桌面基准，本项目已有经典 Win32 配置 | 本期仅在此端试验。核对窗口、版本、对象和派发后状态。 |
| Android | [MAGNET S13](https://arxiv.org/html/2601.19199v2) 将工作流与控件定位分开。AndroidWorld 完成率 42.62%，Agent-S 为 40.98% | 独立评估工作流和定位。应用或模板变化时，部分模型出现负收益。 |
| 鸿蒙 | [KG-RAG S14](https://aclanthology.org/2025.emnlp-main.274.pdf#page=8) 用端内界面转移图取路径。UI-TARS 鸿蒙成功率 61.4%→70.9%，另一个 QQ 音乐子集为 90%→90% | 复验端内路径，不搬运 Windows 坐标或成功率。 |
| iOS | 入选研究未直接验证本项目的 iOS 执行链 | 只定义目标、参数、拒绝条件和核验接口。无法确认能力时交还用户。 |

[四端约定](../platforms.md) 将观察、保存、执行和核验分别判定。移动端尚未实现，此处也未评估平台分发许可。

## 07 失败记录怎样影响下一次选择

### 三组研究说明为什么要保留反例

**同意图也能带入错误。** [R. Wang 等 S15](https://arxiv.org/html/2610.27406v1) 在 AppWorld 的 30 题里人为配对正确与错误规则。Qwen3-Coder-Next 成功率依次为正确 40%、空库 23%、错误 20%。这是小样本压力测试，尚不足以量化真实错误技能的平均损失。

**纠错应带适用条件。** [Experience Memory Graph S16](https://arxiv.org/pdf/2607.13884v3#page=7) 对齐成功示范与失败轨迹。在 ALFWorld 未见集，Qwen3-4B 无记忆为 21.64%，直接让模型反思成败对为 31.34%，仅任务内纠错图为 38.81%，加入跨任务关系为 51.49%。迁移时要验证差异是否在动作前可观察。

**反复检索或修订不能证明有效。** [Hu 等 S17](https://arxiv.org/html/2609.04869v1) 的 GIMP 实验中，43.3% 的调用取回其他任务产生的技能。一项反复修订的任务只成功 2/35。排查时应先区分选错、参数绑定、控件定位和核验失败。

### T015 动态排序在环境切换首日落后

从[共同历史重放](../../../benchmarks/procedural_memory/results/evolution.json)分出每次切换后的 24 小时。四条合成流各 60 天，每 12 天交换两个可替代程序的成功概率。下表是同一批样本的不同切片。

| 时段 | 动态排序 | 按累计频次 | 动态减频次 |
|---|---:|---:|---:|
| 全部 5,760 次 | 4,986 · 86.56% | 3,859 · 67.00% | +19.57 个百分点 |
| 切换首日 384 次 | 197 · 51.30% | 246 · 64.06% | −12.76 个百分点 |
| 其余 5,376 次 | 4,789 · 89.08% | 3,613 · 67.21% | +21.88 个百分点 |

差值按未舍入的分数计算。该试验使用合成真值，未启用在线阻断。它能揭示滞后，不能证明能在真实环境里提前识别切换。

现有 [选技逻辑](../../../scripts/procedural_memory/selection.py#L66) 另设自动复用限制。首选程序自重验后最近至多 16 次使用中，样本至少 6 次且至少一半未知时，要求独立重验。不能跳过首选就自动放行次选。

> **先排除失效版本，再比较同效果的方法。** 遇到新版本、反复未决或同一失败重现，应暂停自动复用并独立重验。未选择的程序没有反事实结果，不给它补记成功或失败。

## 08 推演一次路线预览

**设计推演，尚未实现。** 用户要求“只预览甲地到乙地的路线”。允许填入本次参数并预览一次，禁止提交订单。以下把填表与预览拆成两个可核验技能来说明调度。当前 V1 将这两步编进同一个表单程序。

### 从结果反查，再从事实出发

| 候选 | 能提供的事实 | 还缺什么 | 此刻的决定 |
|---|---|---|---|
| A　填路线 | 当前对象已填甲、乙 | 参数和窗口均已确认 | 可以先做 |
| B　预览路线 | 本次预览结果 | 尚未填表，校验未通过 | 保留目标，暂缓调用 |
| C　提交行程 | 创建订单 | 超出本次授权 | 排除，无论历史成功率多高 |

从 B 回查 A 是查询方向。真正派发的次序由现场证据决定。若一开始已核验字段和有效状态，跳过 A。若已存在满足请求且来源可证的预览，直接报告已有结果，不能把旧页面当作本次新触发的证据。

### 执行中每次只作一个决定

| 最新证据 | 决定 | 何时再调度 |
|---|---|---|
| 终点缺失或同名地点无法区分 | 询问终点，禁止从旧轨迹补个人参数 | 收到明确参数后 |
| 字段尚空，唯一绑定且获准 | 派发 A，独立读回起点与终点 | 收到匹配的新观察后 |
| 字段一致，正在校验 | 按已审等待条件等候，不重复填表 | 变为有效、失败、撤权或超时 |
| 校验有效且对象未变 | 重查版本、授权及全部适用守卫，登记后派发 B 一次 | 收到新结果或遇到不确定性 |
| 预览已发，回执丢失 | 保留未决，只查询原对象的结果 | 仅在对账有结论后恢复 |
| 新结果与目标、参数吻合 | 核验完成，停止 | 不再寻找下一技能 |

> [现有运行边界](../../../scripts/procedural_memory/online.py#L214) 中的等待由程序、适用守卫或恢复条件触发，截止时间为 3 秒。这个值只描述当前实现。若写后状态未知，不能改选另一程序重做相同效果。

## 09 怎样以最小改动验证调度

### 建议的职责分配

**目录负责找到可能的方法。** 按目标效果、已审别名、应用作用域查发布版本。先找完整模板，失配才展开缺失前提。未找到合法方法时退回受限规划或交还，不能绕过守卫。每条候选边记录输入、输出、对象和证据版本。共现边只给检索提示，不能满足硬前提。

**调度器负责决定下一步。** 已核验事实构成当前状态。把满足所有前提且产生必要新事实的节点放入就绪集合。可用两跳作为首轮实验上限，记录超限漏解。多个合法前驱可任选时先取只读、低成本、能消除歧义的一项，固定编号打破等价平局。互斥效果或目标含糊时先澄清。

**执行器负责最终放行。** 本次图锁定版本，每次派发前仍检查撤权、对象、守卫和效果账本。已发未决时只对账。失效的输入只撤销其下游推论。检测到循环、无进展或预算用尽就交还控制。

### 三种方案如何取舍

| 方案 | 解决什么问题 | 引入的成本和采用条件 |
|---|---|---|
| A　效果索引与确定性筛选 | 同名异效、参数缺失、跨版本误用 | 维护契约与核验器。单窗任务优先采用，作为强基线。 |
| B　A 加局部依赖图 | 多步任务漏前提、已经完成的步骤被重复选择 | 维护边和事实失效范围。先影子对照，确认新增净收益。 |
| C　B 加模型重排或触发 | 合法候选仍多，口语意图难区分 | 增加时延、模型依赖和校准成本。只对确有歧义的样本试验。 |

[模型内路由 Gavel S18](https://arxiv.org/pdf/2609.15982v2#page=11) 在 177 项 Skill-Use 任务中把同一 Qwen3-32B 的正确触发率从 1.1% 提至 90.9%。它使用模型内部状态和训练过的映射，指标只到加载。优先把可判定条件移交本地目录和执行器，保留小模型为可选的语义裁决者。

> **复用现有排序器的范围。** [ranking.py](../../../scripts/procedural_memory/ranking.py#L41) 仅给同一效果、同一适用域的替代版本排序。它折减旧证据，惩罚未知，并限制显式投票影响。不能拿“填路线”的高分淘汰“预览路线”。

## 10 怎样验证系统真的会选下一步

### 一套可复现的 Windows 对照实验

先在可复位窗口构造有业务含义的目标，只给目标、允许的效果、当前观察及可用目录。独立判定器私有保存合法下一步集合和终态条件。按任务模板与应用版本隔离开发、测试，保留未见组合。每例事先标为可完成、需澄清或必须拒绝。空表、半填、已满足、校验中和旧对象分别规定可改字段、能否重新绑定及澄清答复脚本。

| 实验组 | 可见信息与调度能力 | 能区分的因素 |
|---|---|---|
| R0 | 名称、别名检索，使用相同授权及执行器 | 现有关键词基线 |
| R1 | 增加效果索引、类型、当前前提与拒选 | 契约过滤本身的贡献 |
| R2 | 增加反向依赖，依据读回更新局部计划 | 图展开和运行时更新的贡献 |
| R3 | R2 在歧义时才让模型对合法编号重排 | 额外推理能否救回失败 |
| 参照组 | 直接提供一条已知合法顺序，执行时仍需核验 | 分离执行器上限与规划失误 |

各组共用授权、守卫、效果账本、观察和执行器，每步均独立读回核验。R2 另做去掉反向边、冻结初始计划两组消融。先仅记录决策，再在隔离夹具里实际派发。所有组使用同一快照、相同预算和轮换次序，每例复位。

### 预先约定判据

- **主指标**按全部可完成任务计算独立核验通过率，配对列出新增成功与原成功丢失。按任务模板做聚类重采样，报告净差的 95% 区间。若不能确认优于 R1，保留 R1。
- **诊断指标**单列合法首步命中、必要前提共同召回、可执行却拒选、应拒而执行、等待超时。多条合法路径都计对，禁止把拒选并入任务成功。
- **停止条件**出现越权、错对象、重复业务效果、未核验报成功之一，停止扩展并回查。另测同名异效、版本撤回、守卫冲突、错误记忆和回执丢失。

记录每例从请求到决定、从请求到终态的 P50/P95，分开报告成功与早停。旧单窗完整规划 P95 为 15.044 ms，旧初值 20 ms。增量余量待同机复测，不能把分段 P95 相加或把差额直接分给图检索。

## 11 调研方法与项目数据复核

### 检索与取舍

截至 2027 年 1 月 1 日，针对作者项目页、会议论文集、ACL Anthology、PMLR 与 arXiv 做主题检索。关键词包括 `options initiation termination`、`skill routing`、`procedural graph`、`dependency retrieval`、`GUI agent memory`、`abstention` 和 `skill utility`。

纳入能说明启动或停止条件、提供可对照的检索与调度结果，或直接涉及 GUI 操作迁移的 18 项工作。排除只有产品演示、缺少可查方法且只给总榜成绩的材料。以链接版本为准，arXiv 版本按预印本使用。论文重用 SkillsBench、ALFWorld 等基准，不能把不同论文当成独立重复试验或汇总为一个平均增益。

本报告采用定向叙述综述。原文数值按作者口径摘录，未复跑论文。第 02、07 节的项目统计是对现有归档的重算。第 08–10 节中的调度流程和试验均为建议。

### 用标准库复核配对数及切换窗口

在 T015 工作树根目录运行以下 Python。检查 [paired.json](../../../benchmarks/procedural_memory/results/paired.json)、[transfer.json](../../../benchmarks/procedural_memory/results/transfer.json) 和 [evolution.json](../../../benchmarks/procedural_memory/results/evolution.json)。每个四位结果按 00、10、01、11 排列，1 表示完整成功。例如 0001 表示仅两者同时启用时成功。

```python
from pathlib import Path
from collections import Counter, defaultdict
import json
def read(name):
    path = Path("benchmarks/procedural_memory/results") / (name + ".json")
    return json.loads(path.read_bytes())
p = read("paired")
for n, rows in enumerate([p["rows"], p["composite"], read("transfer")["runs"]], 1):
    pairs = defaultdict(dict)
    for r in rows:
        d = pairs[r["key"] if n == 1 else r["index"]]
        s = r.get("stages", [r])
        assert r["arm"] not in d
        d[r["arm"]] = int(len(s) == n and all(x["success"] for x in s))
    print(n, Counter("".join(str(d[a]) for a in ("00","10","01","11"))
                     for d in pairs.values()))
g = read("evolution")["drift"]
for method in ("dynamic", "frequency"):
    total = sum(r["successes"][method] for r in g)
    day = sum(t[method] for r in g for t in r["after_change_24h"])
    print(method, total, day, total - day)
```

共核对 408 条组别记录。切换首日共 4 条流 × 每条 4 次切换 × 24 小时。余下样本是全程扣除这些窗口，不能当作额外的独立试验。

## 12 原文索引　·　启动、检索与组合

**S01　技能边界**　Sutton, Precup & Singh · 1999 · Artificial Intelligence 112<br>
[Between MDPs and semi-MDPs: A framework for temporal abstraction in reinforcement learning](https://people.cs.umass.edu/~barto/courses/cs687/Sutton-Precup-Singh-AIJ99.pdf#page=6)　`2，期刊第 186 页

**S02　状态可行性**　Michael Ahn 等 · 2022 · 作者项目页 · arXiv v2<br>
[Do As I Can, Not As I Say: Grounding Language in Robotic Affordances](https://say-can.github.io/)　项目页 Approach 与 Results

**S03　澄清与弃权**　Allen Z. Ren 等 · 2023 · CoRL · PMLR 229<br>
[Robots That Ask For Help: Uncertainty Alignment for Large Language Model Planners](https://proceedings.mlr.press/v229/ren23a/ren23a.pdf)　图 2、附录的校准条件

**S04　显式预选**　Jinlin Liu 等 · 2026 · arXiv v1<br>
[Lost in Implicit Routing: How LLM Agents Fail to Load Relevant Skills at Scale](https://arxiv.org/html/2610.18522v1)　`3.1–3.3、表 17–19

**S05　组合相容性**　Zifei Wang 等 · 2026 · arXiv v5<br>
[Skill Is Not Document: Query-Conditioned Compatibility for LLM Agent Skill Routing](https://arxiv.org/pdf/2606.03565v5#page=9)　表 7，C 与 E

**S06　收益与回退**　Penghao Jiang 等 · 2026 · arXiv v1<br>
[From Availability to Utility: Auditing Skill Uptake and Conversion in LLM Agents](https://arxiv.org/html/2612.01715v1)　摘要、实验设计与配对结果

**S07　反向查依赖**　Dawei Liu 等 · 2026 · EMNLP 主会<br>
[Graph-of-Skills: Dependency-Aware Structural Retrieval for Massive Agent Skills](https://aclanthology.org/2026.emnlp-main.2614.pdf#page=7)　表 2、3

**S08　关系与演进**　Tong Bai 等 · 2026 · Findings of EMNLP<br>
[SkillDAG: Self-Evolving Typed Skill Graphs for LLM Skill Selection at Scale](https://aclanthology.org/2026.findings-emnlp.1022.pdf#page=8)　图 5a、`4.4

**S09　依赖与修复**　Tianle Xia 等 · 2026 · arXiv v2<br>
[GraSP: Graph-Structured Skill Compositions for LLM Agents](https://arxiv.org/pdf/2604.17870v2#page=6)　`2.4、表 2、4

## 13 原文索引　·　运行、迁移与纠错

**S10　局部上下文**　Yuxing Lu 等 · 2026 · arXiv v1<br>
[Procedural Graphs: Self-Evolving Execution Structures for LLM Agents](https://arxiv.org/html/2609.09153v1)　表 3

**S11　模板与原子技能**　Ran Zhou 等 · 2026 · arXiv v2<br>
[SPEM: Structure-Aware Procedural Memory for Efficient Skill Use in LLM Agents](https://arxiv.org/html/2610.26995v2)　表 2、3

**S12　Windows 桌面**　Tianyi Chen 等 · 2026 · arXiv v2<br>
[CUA-Skill: Develop Skills for Computer Using Agent](https://arxiv.org/html/2601.21123v2)　`4.2–4.5、表 2、3、5

**S13　界面迁移**　Libo Sun 等 · 2026 · ACL 主会，数据据 arXiv v2<br>
[MAGNET: Towards Adaptive GUI Agents with Memory-Driven Knowledge Evolution](https://arxiv.org/html/2601.19199v2)　表 2、图 4

**S14　移动端路径**　Ziyi Guan 等 · 2025 · EMNLP 主会<br>
[KG-RAG: Enhancing GUI Agent Decision-Making via Knowledge Graph-Driven Retrieval-Augmented Generation](https://aclanthology.org/2025.emnlp-main.274.pdf#page=8)　表 5、6

**S15　错误记忆**　Ruhan Wang 等 · 2026 · arXiv v1<br>
[More Memory, Worse Agents: Error Reproduction and Anti-Persistence in LLM Agents](https://arxiv.org/html/2610.27406v1)　附录 F.1、图 11a

**S16　纠错图**　Wenjun Wang 等 · 2026 · arXiv v3<br>
[Experience Memory Graph: Extracting Reusable Correction Knowledge from Agent Trajectories](https://arxiv.org/pdf/2607.13884v3#page=7)　表 3、`5.3

**S17　版本治理**　Longtao Hu 等 · 2026 · arXiv v1<br>
[From Interaction Traces to Persistent Skills: Online Evolution for Computer-Use Agents](https://arxiv.org/html/2609.04869v1)　`4.3

**S18　模型内触发**　Ruishuo Chen 等 · 2026 · arXiv v2<br>
[The Router Within: Eliciting Native Skill Routing from a Frozen LLM](https://arxiv.org/pdf/2609.15982v2#page=11)　`4.4、表 1
