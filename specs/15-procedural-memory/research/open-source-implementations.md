# 程序记忆开源实现调研

**建议先做三件事。** 用 τ-bench 的逐题重复方法找出模型表现不稳定的环节，用 SkillsBench 的配对与隔离检查测量增益，再借鉴 ReasoningBank 将成功步骤和错误教训分开提炼。Windows 继续使用现有录制、审核与执行链。先验证一条等待或停止条件能挽回多少任务，再为需要顺序依赖的场景加入完整程序。

```mermaid
flowchart TD
    A["空库重复运行 · τ-bench"] --> B{"同题首次表现"}
    B -->|稳定且低成本| C["只留统计与反例"]
    B -->|有成有败| D["对照分歧前后的证据 · ReasoningBank"]
    B -->|持续失败或缺证| E["核对感知、授权和可行方法"]
    E -->|有独立证据| D
    D --> F["候选守卫或步骤 · 人工审核与版本冻结"]
    F --> G["按应用与意图召回 · EvoSkill-GUI"]
    G --> H["宿主复核、采纳或拒绝、派发与读回"]
    H --> I["按场景配对 · SkillsBench"]
    I --> J["同题复跑 · 同期空库对照"]
    I --> K["先隔离任务家族再提炼 · 留出验证"]
```

**图示为建议的试验流程。** 同题组和迁移组分别建库，目标家族在归纳前就须隔离。图中的项目名标出方法出处。没有将第三方运行器接入药丸。

调研日期为 2027-01-01 UTC，工作区为 `feat/procedural-memory-v1`，基于 `42f492e` 及其本地实验文件。按“可复核源码、是否能隔离记忆贡献、是否适合当前 Windows 和 Freefall 宿主”筛选。下列 12 个项目查阅了固定版本的源码或发布材料，10 个有明确的 MIT 或 Apache-2.0 许可文件，另 2 个只作研究参考。许可列指所查项目或组件，外部数据、模型和第三方依赖单独核对。未运行外部项目，未启动模型或 OSWorld。

[38 个固定版本源码入口与许可索引](open-source-evidence.csv) · [本地复算结果](open-source-checks.json) · [离线复算脚本](audit_reference_sets.py) · [专题规格](../topic-spec.md)

## 1　优先读的五个实现

| 项目及许可 | 具体可复用的做法 | 移植边界 |
| --- | --- | --- |
| [τ-bench](https://github.com/sierra-research/tau-bench/tree/59a200c6d575d595120f1cb70fea53cef0632f6b) · [MIT](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/LICENSE) | 按题统计多次独立复位的成功数和全部成功概率。 [重复回合](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py#L58-L95) · [一致性计分](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py#L181-L203) | 客服工具环境。异常分数不能照搬为桌面能力失败。 |
| [SkillsBench](https://github.com/benchflow-ai/skillsbench/tree/c4fd665ad7221c9071263668fd77adf6ad3703d7) · [Apache-2.0](https://github.com/benchflow-ai/skillsbench/blob/c4fd665ad7221c9071263668fd77adf6ad3703d7/LICENSE) | 冻结任务清单、控制技能目录注入并审计对照组轨迹。 [运行清单](https://github.com/benchflow-ai/skillsbench/blob/c4fd665ad7221c9071263668fd77adf6ad3703d7/experiments/scripts/run_opencode_daytona_ablation.py#L237-L249) · [条件切换](https://github.com/benchflow-ai/skillsbench/blob/c4fd665ad7221c9071263668fd77adf6ad3703d7/experiments/scripts/run_opencode_daytona_ablation.py#L302-L331) | 终端代理脚本依赖特定运行环境。未检出标记不能证明无污染。 |
| [ReasoningBank](https://github.com/google-research/reasoning-bank/tree/ed80611788292ea739f1effd31f16c53823b8a0d) · [Apache-2.0](https://github.com/google-research/reasoning-bank/blob/ed80611788292ea739f1effd31f16c53823b8a0d/LICENSE) | 按结果区分成功方法与失败教训，检索相近记忆。 [分流提炼](https://github.com/google-research/reasoning-bank/blob/ed80611788292ea739f1effd31f16c53823b8a0d/WebArena/induce_memory.py#L125-L184) · [成败提示](https://github.com/google-research/reasoning-bank/blob/ed80611788292ea739f1effd31f16c53823b8a0d/WebArena/prompts/memory_instruction.py#L15-L61) | WebArena 版本会记录原始推理和动作，且二分奖励。 |
| [EvoSkill-GUI](https://github.com/ZJU-REAL/EvoSkill-GUI/tree/b3b976f391ebb3885f7c42267ec6df76154379c9) · [Apache-2.0](https://github.com/ZJU-REAL/EvoSkill-GUI/blob/b3b976f391ebb3885f7c42267ec6df76154379c9/LICENSE) | 意图、关键词和应用元数据筛选，失败后按诊断修订。 [元数据召回](https://github.com/ZJU-REAL/EvoSkill-GUI/blob/b3b976f391ebb3885f7c42267ec6df76154379c9/src/mobile_world/skills/skill_retriever.py#L78-L130) · [执行与修订](https://github.com/ZJU-REAL/EvoSkill-GUI/blob/b3b976f391ebb3885f7c42267ec6df76154379c9/src/mobile_world/skills/evolution_loop.py#L383-L434) | 公开核心为移动端。循环中正分即成功，不适合直接用于有部分分的评测。 |
| [Agent S4](https://github.com/simular-ai/Agent-S/tree/6c25f31303bed7f8bd05265577fcd91ba5890471) · [Apache-2.0](https://github.com/simular-ai/Agent-S/blob/6c25f31303bed7f8bd05265577fcd91ba5890471/agent_s4/LICENSE) | 固定各候选版本，核对验证任务完整性再累计评价。 [演化目标](https://github.com/simular-ai/Agent-S/blob/6c25f31303bed7f8bd05265577fcd91ba5890471/agent_s4/README.md#L3-L17) · [默认任务集](https://github.com/simular-ai/Agent-S/blob/6c25f31303bed7f8bd05265577fcd91ba5890471/agent_s4/README.md#L85-L89) | 演化对象是 Python 工具接口。默认 OSWorld V2 与本项目清单不同。 |

### 先测模型在没有这条经验时能做到什么

**τ-bench** 在同一任务上运行多轮，将各题满分成功次数分开统计。假设同一任务独立复位 3 次，只有 2 次首次尝试完全成功。单次成功率估计为 2/3，任取两次均成功的估计为 1/3，三次全部成功的观测为 0。三者分别由 `C(2,k) / C(3,k)` 得到。三次里只要有一次成功就算通过，会掩盖不稳定性。见[一致性计分](https://github.com/sierra-research/tau-bench/blob/59a200c6d575d595120f1cb70fea53cef0632f6b/tau_bench/run.py#L181-L203)。

在本项目中，3 次用于筛查，不能据此认定任务已稳定或模型不会做。固定模型、提示、工具、预算和初始快照，仅改变受支持的采样种子。模型不支持种子时记录实际配置与重复次序。分别记录首次整题满分、局部首次动作成功、返工步数和部分分。环境失败、清理失败、未核验结果单列。不能把环境错误归成模型错误，再据此生成守卫。

**SkillsBench** 的消融脚本用同一任务目录，按条件决定是否传入技能目录，再检查空库轨迹里是否出现技能路径，见[条件切换](https://github.com/benchflow-ai/skillsbench/blob/c4fd665ad7221c9071263668fd77adf6ad3703d7/experiments/scripts/run_opencode_daytona_ablation.py#L302-L331)和[污染检查](https://github.com/benchflow-ai/skillsbench/blob/c4fd665ad7221c9071263668fd77adf6ad3703d7/experiments/scripts/run_opencode_daytona_ablation.py#L366-L411)。本项目还要隔离库快照、会话历史、检索缓存和上一题生成的文件。执行前记录实际加载的版本集合，执行后复核调用记录。缺失日志要标为未核实。只查路径字符串会漏掉提示词中已经包含的经验。

### 再决定哪些内容值得进入记忆

**ReasoningBank** 的 WebArena 实现将成功与失败交给不同提示生成记忆，保存查询与过程记录，再按相近任务检索。适合借鉴的是分开提问。成功时问“哪项前提和动作导致了可观察的正确变化”，失败时问“哪项前提被违反，什么新证据能解除限制”。[原实现](https://github.com/google-research/reasoning-bank/blob/ed80611788292ea739f1effd31f16c53823b8a0d/WebArena/induce_memory.py#L125-L184)还保留推理过程，能使用自动评价说明。我们只保留经授权的符号、来源引用和可核验变化。评分器内部理由、原始输入与模型隐含推理均不进入可检索技能。

以校验中的表单为例，若点击曾被拒绝，等待后成功，且期间没有改值、换对象或切换窗口，可提出“校验中先观察”的候选。若等待期间又改了字段，就无法把成功归因于等待。[现有归纳器](../../../scripts/procedural_memory/mining.py)已处理这种歧义。经[独立对照和审核](../../../scripts/procedural_memory/release.py)后才可发布。稳定场景优先不发布完整程序，顺序确有额外价值时才保留程序。

**EvoSkill-GUI** 用意图、关键词和应用信息打分。实际实现组合词项覆盖、Jaccard、应用和关键词加分。适合做轻量召回对照。中文连续文本分词、阈值与候选数需用本项目数据标定。其[执行与修订](https://github.com/ZJU-REAL/EvoSkill-GUI/blob/b3b976f391ebb3885f7c42267ec6df76154379c9/src/mobile_world/skills/evolution_loop.py#L383-L434)在正分时停止修订，[隔离判分理由](https://github.com/ZJU-REAL/EvoSkill-GUI/blob/b3b976f391ebb3885f7c42267ec6df76154379c9/src/mobile_world/skills/verifier.py#L227-L242)按满分区分成功。对允许部分分的 OSWorld 应分开保存奖励、满分与业务回执。公开仓库的可查实现集中在移动端，[首页桌面结果](https://github.com/ZJU-REAL/EvoSkill-GUI/blob/b3b976f391ebb3885f7c42267ec6df76154379c9/README.md#L118-L132)不构成我们已复现的 Windows 路径。

**Agent S4** 适合借用实验管理方法。它把学习用轨迹与验证任务隔离，复评前[版本锁定](https://github.com/simular-ai/Agent-S/blob/6c25f31303bed7f8bd05265577fcd91ba5890471/agent_s4/operators/reevaluation.py#L180-L201)，检查结果是否漏题以及是否存在无效的基础设施反馈。我们冻结已审程序和守卫版本，继续由宿主选择、派发和核验。其[默认任务集](https://github.com/simular-ai/Agent-S/blob/6c25f31303bed7f8bd05265577fcd91ba5890471/agent_s4/README.md#L85-L89)为 OSWorld V2，论文成绩和自带划分不能混入本项目锁定的 360 题。

## 2　按组件择用的五个实现

| 项目及许可 | 具体可复用的做法 | 移植边界 |
| --- | --- | --- |
| [Work2Skill](https://github.com/china-qijizhifeng/Work2Skill/tree/f2ecdc9992749952864d05fb864d670b782dee0a) · [MIT](https://github.com/china-qijizhifeng/Work2Skill/blob/f2ecdc9992749952864d05fb864d670b782dee0a/LICENSE) | 动作投影、输入摘要、证据关键帧引用和交付清单。 [动作投影](https://github.com/china-qijizhifeng/Work2Skill/blob/f2ecdc9992749952864d05fb864d670b782dee0a/WorkRecorder/packages/active_capture/application/input_events/skill_projection.py#L44-L85) · [输入汇总](https://github.com/china-qijizhifeng/Work2Skill/blob/f2ecdc9992749952864d05fb864d670b782dee0a/WorkRecorder/packages/active_capture/application/input_events/skill_projection.py#L107-L123) | 录制实现针对 macOS 和 Linux。任务 ID 大量重合，外部数据单独管理。 |
| [Microsoft UFO](https://github.com/microsoft/UFO/tree/eae3c0a8d168c47cb10df0652e293e092eda1078) · [MIT](https://github.com/microsoft/UFO/blob/eae3c0a8d168c47cb10df0652e293e092eda1078/LICENSE) | 演示记录转摘要，用户选择保留，按应用与子任务建索引。 [人工审核](https://github.com/microsoft/UFO/blob/eae3c0a8d168c47cb10df0652e293e092eda1078/record_processor/record_processor.py#L42-L75) · [子任务摘要](https://github.com/microsoft/UFO/blob/eae3c0a8d168c47cb10df0652e293e092eda1078/ufo/experience/summarizer.py#L100-L118) | 原生记录输入格式、向量库和模型依赖需适配。 |
| [SkillRL](https://github.com/aiming-lab/SkillRL/tree/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d) · [MIT](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/LICENSE) | 按层限制候选，依据失败样本产生待审增量。 [分层检索](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/memory/skills_only_memory.py#L305-L371) · [失败归纳](https://github.com/aiming-lab/SkillRL/blob/4d984d455b9b02f0bad283cbe9ab3d66a7e5b89d/agent_system/memory/skill_updater.py#L136-L182) | 原工作有训练环节，模板模式与向量模式的候选限制不同。 |
| [ACE](https://github.com/ace-agent/ace/tree/82709de050e1db6e6ef2f07bcb0393560b94992a) · [Apache-2.0](https://github.com/ace-agent/ace/blob/82709de050e1db6e6ef2f07bcb0393560b94992a/LICENSE.txt) | 记录条目级帮助、干扰及中性反馈，识别相近条目。 [反思标签](https://github.com/ace-agent/ace/blob/82709de050e1db6e6ef2f07bcb0393560b94992a/ace/core/reflector.py#L13-L21) · [反馈更新](https://github.com/ace-agent/ace/blob/82709de050e1db6e6ef2f07bcb0393560b94992a/ace/ace.py#L510-L530) | 模型归因仅能作为复审线索。该版本整理器仅完整支持新增操作。 |
| [Proced-Mem](https://github.com/qpiai/Proced_mem_bench/tree/0804875216391ae98aae8b8109657fd404faf61f) · [Apache-2.0](https://github.com/qpiai/Proced_mem_bench/blob/0804875216391ae98aae8b8109657fd404faf61f/LICENSE) | 可插拔检索接口与命中、精确率、召回率指标。 [检索接口](https://github.com/qpiai/Proced_mem_bench/blob/0804875216391ae98aae8b8109657fd404faf61f/procedural_memory_benchmark/benchmark/retrieval_interface.py#L45-L77) · [检索指标](https://github.com/qpiai/Proced_mem_bench/blob/0804875216391ae98aae8b8109657fd404faf61f/procedural_memory_benchmark/benchmark/metrics_calculator.py#L26-L60) | 仓库将 OSWorld 标为待发布。检索质量不能替代执行奖励。 |

**平台分工。** Windows 侧优先借鉴 UFO 的人工保留流程，Work2Skill 的[产物来源](https://github.com/china-qijizhifeng/Work2Skill/blob/f2ecdc9992749952864d05fb864d670b782dee0a/AgenticSkillInduction/bindings.py#L824-L838)可用于追踪“哪批经授权的证据生成哪个版本”。将事件、槽位、适用条件、核验结果和来源版本放到通用层。Android、iOS、鸿蒙分别实现现场观测、目标绑定、权限与读回。手机端的可访问性树和 Windows UIA 只在宿主侧解释。平台间迁移的图式必须重新证明前置条件和后效。

**选择与精简。** SkillRL 的分层候选预算可用于限制进入 4B 上下文的内容。必要守卫独立查询，不参与普通程序的排序淘汰。ACE 的帮助或干扰标记可提示人工复核，不能充当发布证据或执行成功。用 Proced-Mem 的分层检索评估思路定位“没找到”“找错了”。它的[发布范围](https://github.com/qpiai/Proced_mem_bench/blob/0804875216391ae98aae8b8109657fd404faf61f/README.md#L29-L33)仍将 OSWorld 列为待发布。

## 3　最贴近题目的两份公开研究材料

| 研究材料 | 值得对照 | 使用限制 |
| --- | --- | --- |
| [Skill-Evo4GUI](https://github.com/LongtaoHu/Skill-Evo4GUI/tree/d13b1b5097f951c74e540270785d325eb108c45d) · [许可未明](https://github.com/LongtaoHu/Skill-Evo4GUI/tree/d13b1b5097f951c74e540270785d325eb108c45d) | 核对适用与排除条件、版本快照、重复抑制和来源链。 [公开范围](https://github.com/LongtaoHu/Skill-Evo4GUI/blob/d13b1b5097f951c74e540270785d325eb108c45d/README.md#L20-L26) · [技能结构](https://github.com/LongtaoHu/Skill-Evo4GUI/blob/d13b1b5097f951c74e540270785d325eb108c45d/schemas/skill_schema.json#L10-L25) | 仅见提示、结构样例及示例技能，未见可复跑的协调器。 |
| [Demystifying Agent Skills](https://github.com/zhiyuanjiang04/demystify-agent-skills/tree/e4abe2464c3325f1ef0c8e39dd0e919377cc9efa) · [许可未明](https://github.com/zhiyuanjiang04/demystify-agent-skills/tree/e4abe2464c3325f1ef0c8e39dd0e919377cc9efa) | 将候选池、显式选取、执行日志和失误归因分开分析。 [日志选取统计](https://github.com/zhiyuanjiang04/demystify-agent-skills/blob/e4abe2464c3325f1ef0c8e39dd0e919377cc9efa/pm2s-clean/scripts/retrieval/summarize_execution_retrieval.py#L246-L274) · [精确率与召回率](https://github.com/zhiyuanjiang04/demystify-agent-skills/blob/e4abe2464c3325f1ef0c8e39dd0e919377cc9efa/pm2s-clean/scripts/retrieval/summarize_execution_retrieval.py#L179-L185) | 从日志推断名称不能确认真实派发，需要宿主回执。 |

**Skill-Evo4GUI 与我们的第二轮目标最接近。** 其[调用记录](https://github.com/LongtaoHu/Skill-Evo4GUI/blob/d13b1b5097f951c74e540270785d325eb108c45d/schemas/telemetry_schema.json#L27-L46)分开记载查找调用、重复抑制、已加载名称和库快照，[来源链](https://github.com/LongtaoHu/Skill-Evo4GUI/blob/d13b1b5097f951c74e540270785d325eb108c45d/schemas/provenance_schema.json#L1-L15)将修订与来源会话关联。现有仓库只有 15 个文件，不能仅凭该仓库复跑完整系统。其[论文第 4 节](https://arxiv.org/html/2609.04869v1#S4)覆盖四个应用共 81 题，每域重复 20 至 40 轮。前五轮均为空库，之后带库组平均高出 5.7 至 18.6 个百分点。但 Writer 在两组均为空库时已相差 9.1 个百分点，而且每个领域的每种条件只做了一条长跑。没有证据可将这个范围直接当作本项目第二轮预期提分。

**检索与使用还隔着一次决策。** Demystifying Agent Skills 从执行文本与结构日志抽取被选择的技能名，和允许的候选集、标注相关集比较。可用于检查错误召回。实际动作仍要由宿主回执确认。[SkillsBench 论文](https://arxiv.org/html/2602.12670v1#S4)在其 84 项任务的分析中报告 16 项使用技能后得分下降。即使均分上涨，也必须保留退步场景，检查技能是否干扰了原本能完成的任务。

## 4　两项本地核对改变了优先级

### Work2Skill 的示范与本项目题目高度重合

以[公开示范任务 ID 清单](https://github.com/china-qijizhifeng/Work2Skill/blob/f2ecdc9992749952864d05fb864d670b782dee0a/DownstreamTasks/selected_task_ids.json)的 286 个唯一编号，精确匹配[本项目排程](../../../benchmarks/procedural_memory/results/learning_goals/schedule.csv)和[试点清单](../../../benchmarks/procedural_memory/osworld_pilot.csv)。只读取公开编号，未下载示范轨迹或答案，未向外部提交项目清单。

| 本项目范围 | 题数 | 同 ID | 占比 | 未命中 |
| --- | ---: | ---: | ---: | ---: |
| 同题复跑全集 | 360 | 285 | 79.2% | 75 |
| 试点 | 30 | 25 | 83.3% | 5 |
| 迁移候选 | 217 | 171 | 78.8% | 46 |

试点与迁移候选均属于全集，不能把三行相加。迁移候选中，同号数量分别为浏览器 38/42、GIMP 13/23、LibreOffice 84/108、Thunderbird 12/12、VLC 7/13、VS Code 17/19。

**先借实现，隔离示范。** 同号意味着存在同题接触风险，不能证明当前评测已经污染。没有同号也不能直接认定为未见任务。正式首轮继续空库，第二轮只读本次首轮经审核的冻结经验。若另做外部示范增强试验，单设条件并登记来源，先排除目标任务、目标家族和近似模板。不能一次性删去 171 道评测题，否则迁移候选中的 Thunderbird 会全部消失。

### 44 次采纳与 7 道额外完成分别说明什么

复算[既有 Windows 隔离场景表](../../../benchmarks/procedural_memory/results/call_usage_v1/scenarios.csv)，按场景、配置配对。下表的成功数是完整场景通过数，调用按阶段累计。同一任务可能采纳多次。

| 场景集 | 空库成功 | 仅守卫 | 仅程序 | 联用 | 联用时程序采纳次数 | 联用相对仅守卫的挽回 / 退步 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: |
| 单项 48 例 | 20 | 36 | 48 | 48 | 48 | 12 / 0 |
| 两段 30 例 | 4 | 20 | 20 | 30 | 40 | 10 / 0 |
| 三段 24 例 | 1 | 17 | 11 | 24 | 44 | 7 / 0 |

三段组合中，守卫单独使用比空库多完成 16 例。加入程序又多完成 7 例。**优先做能独立使用的守卫，再验证完整顺序的边际价值。** 不能以 7 除以 44 当成单次调用的成功率。这里复算的是受控表单记录，未重新执行窗口或模型，不代表 OSWorld 或跨应用表现。

## 5　给程序记忆分支的实施顺序

| 顺序 | 对照代码 | 建议交付与验收 |
| --- | --- | --- |
| ① 先建空库校准记录 | [现有单回合适配器](../../../benchmarks/decision_studies/osworld-verified/verified_adapter.py) · τ-bench | 单独存放 30 题 × 3 次复位结果。每题保留初态、参数版本、首次尝试、终态、成本和无效原因。重复试验不写入正式单回合计分表。 |
| ② 拆开建议与采纳 | [场景计数](../../../benchmarks/procedural_memory/call_usage.py) · Skill-Evo4GUI | 旧表会检查选中与采纳的一致性。新增只读建议模式另记检索命中、拒绝原因、程序采纳、守卫触发、实际派发及独立读回，允许选中但未采纳。按每场景统计零调用和多次调用。 |
| ③ 最小化经验 | [归纳](../../../scripts/procedural_memory/mining.py) · [独立审核](../../../scripts/procedural_memory/release.py) · ReasoningBank | 对照成功和失败轨迹的第一处分歧，保留现场事实、触发条件、解除条件与反例。状态不明时不自动重发。已能稳定完成的部分留统计。 |
| ④ 冻结后配对 | [建议接口](../../../scripts/procedural_memory/advice.py) · [选择逻辑](../../../scripts/procedural_memory/selection.py) · [正式计分](../../../benchmarks/procedural_memory/learning_scores.py) | 在宿主 `decide` 前按当前证据查询。没有有效绑定时回到原策略，未决动作先对账。新回合比较原策略、守卫、程序与联用。空库组须能核对实际加载集合为空。 |
| ⑤ 独立验证迁移 | [图式试验](../../../scripts/procedural_memory/focus_memory.py) · [迁移协议](../learning-goals.md) · Agent S4 | 目标家族在提炼前隔离，冻结图式后在新场景重绑。按族报告挽回、退步、未命中和成本。最终在另一 Freefall 项目封存任务外验。 |

**第一项先做离线回执校验。** 用模拟记录验证三类情况。一次候选命中后被拒绝应记零次派发。一次派发缺结果应留未决，不能算成功或执行第二次。空库组出现技能加载或缺复位证据时该组停止汇总。上述条件通过后再考虑实机试点。

正式试验分别计算第二轮带库减首轮空库、第二轮带库减第二轮同期空库，以及两次空库之差。第一项反映用户看到的进步，第二项估计记忆贡献，第三项观察重复运行的漂移。校准样本不重复充当对照，未见场景的成绩单独列出。

## 6　如何复核

所有仓库按[证据索引](open-source-evidence.csv)中的提交固定，文件链接可直达所查行。比较结果只由本地归档和一份外部编号表计算。获取与上文相同版本的 `selected_task_ids.json` 原始文件后，在专题工作树根目录运行以下命令。脚本只用 Python 标准库，不联网，不读取模型或用户操作记录，不写入任何程序库。它对照输入摘要校验版本，仅向终端打印汇总。

```powershell
python -B specs/15-procedural-memory/research/audit_reference_sets.py .\selected_task_ids.json
```

检查输出与[本次汇总](open-source-checks.json)是否一致。同号检查没有比较任务语义、任务版本差异或跨应用依赖。源码核对证明所列机制在该版本有实现，未验证第三方安装、模型成本和本机 Windows 兼容性。
