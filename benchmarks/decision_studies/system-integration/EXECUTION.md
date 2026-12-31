# Arena 的 6,587 分由谁执行

[原始结算](FULL24.md) · [逐项核对](full-24-evidence.json) · [校验程序](verify_full24.py) · [接入进度](../../../specs/13-adaptive/research/desktop-candidate-evidence.md)

**6,587 是 develop 上独立运行的端侧评测控制器的一轮实得分。** 分支合并、在合并代码上运行评测、从产品入口完成任务是三种验收。前两项已完成。产品入口在同一场地的总分仍未知。后续的接入实验不能回填到这次成绩。

## 谁掌握控制权

以下追溯 `96ccd9b` 的运行 `4782f4ca140b4d74b727c17be4b04142`。按调用方的输入、状态所有者、最终发送位置及验收证据判断归属。

1. [run_local.run](../../semantic_perception/run_local.py#L208) 每题启动 [ArenaHost](../../semantic_perception/arena_host.py#L215)。宿主选择题目，配置离线无头 Chromium 的英文连续场地，读取[公开规则](../../semantic_perception/arena_prompts.json)，代点开始。控制器得到说明、遮挡部分区域的截图和进程音频衍生的语音事件。代码接口未传题号、浏览器对象、答案或分数。说明含任务规则，宿主和控制器也在同一进程，未做进程级信息流证明。
2. [采集循环](../../semantic_perception/run_local.py#L286) 每次取图，使用抓图起止时刻的中点和新到语音调用 [Controller.tick](../../semantic_perception/agent.py#L1450)。[控制器](../../semantic_perception/agent.py#L371) 自己持有视觉流、历史、在途任务和事实记忆。它能按交互类型提出跟踪、连线、编辑、匹配和填表动作，也可以调用通用规划。
3. 本机 Qwen3.8-4B 在独立进程中负责解析和规划。CPU SonicDecision Pro 处理受限的文字候选，未直接读取连续视频。本轮使用端侧 OCR 和语音，未启用 Florence。一次移动不等于一次模型决策。模型清单没有逐张量证明所有服务的实际驻留权重。
4. [Transport](../../semantic_perception/action_trace.py) 关联提案和回执。[DispatchGuard](../../semantic_perception/run_local.py#L89) 检查动作时效，对特定操作在发送前复核语音。[派发点](../../semantic_perception/run_local.py#L300) 通过 [ArenaHost](../../semantic_perception/arena_host.py#L363) 的 Playwright 鼠标和键盘执行，再交还控制器。最终由场地结算，[audit](../../semantic_perception/audit.py#L220) 核查截图、记录与分数。这里的 sent 表示发送调用返回，产品的窗口许可和独立效果核验没有参与。

## 与三条产品路径的关系

按[仓库的入口分组](../../../specs/13-adaptive/research/system-integration.md)列出。CLI 和服务端分别拥有产品运行实例。三条路径无需串联运行。若按职责分为持续感知、上层决策和动作反馈，评测也有这三种功能，均由评测控制器组织。

| 路径 | 共享代码和机制 | 本轮未执行的部分 |
|---|---|---|
| [药丸看屏](../../../scripts/pill_screen.py) | 端侧模型基础设施。后续产品可用 DecisionMemory 记录控件可见性 | 窗口 View、UIA/OCR 融合、[Controller.perform](../../../scripts/screen_control/loop.py)、用户确认、系统命中检查、P0/P1/P2 输入、窗口动作账本及读回 |
| [Adaptive 实验运行时](../../../scripts/adaptive/runtime.py) | [LocalPlanner](../../semantic_perception/local_planner.py) 复用 LocalQwen、请求和严格 JSON 解析 | Runtime 的版本、检查点、计划采纳、Executor 合法选项、[RealAdapter](../../../scripts/adaptive/real_adapter.py) 两次许可、一次性动作和独立读回。当前真实适配器只接已批准的 1–12 步 set、type、invoke |
| [Freefall CLI](../../../src/freefall/cli.py#L1070) 与[服务端](../../../src/freefall/server/session.py#L1349) | [感知库](../../../src/freefall/perception/)、[DecisionMemory](../../../src/freefall/perception/decision_memory.py)、[Sonic 选择器](../../../src/freefall/decide/sonic.py) 等可复用组件 | 产品帧缓冲、Brain 或 SessionBrain、SafetyGate 或 WireGate、输入执行器、中断和完成核验 |

归档的 153 份文件中有 93 份来自评测代码、55 份来自 src/freefall、4 份来自 scripts，另有一份 OCR 文件。scripts 下只有 adaptive 的初始化、broker、strict_json 和 local_llama。与运行提交比对时 143 份逐字节相同，10 份仅换行不同。到审计点 `f713b25` 为止，src、scripts、app 和 pyproject.toml 相对运行提交无差异。清单说明归档范围，不能替代动态调用栈。控制权判断同时依据调用点和 13 项原始日志。

## 得分的边界和迁移难点

- 59,416 帧，1,177 条提案，1,176 条 sent。C1 有 1 条因语音变化被否决。E3 另有一次安全释放。391 条 readback 是评测事件，不能当作产品核验成功数。B2、E1、E4 均未发出操作。
- A1 的 10 次点击来自关系跟踪。E3 的 817 次发送中有 754 次移动。日志中相邻且同为 move 的动作有 722 对，每对的序号均前进，派发时刻差中位数 75.7 ms，全部小于 250 ms。另有 722 次轨迹外推在[旁路复核](../../semantic_perception/motion_review.py)中记录。数量相同不能证明外推驱动了动作。
- C2、D2、E2 共提前安排 37 次计算，12 次在需求匹配时已经就绪。没有关闭该能力的同条件对照，不能据此分摊得分。使用交互类别先验也未证明能泛化到全新规则。
- Freefall 默认最高 4 Hz，View 约 3 Hz。评测的视觉断流阈值为 250 ms。合成实验以 4 Hz 和 3.99 Hz 分别采样，5 次连续移动中检测到 0 次和 5 次超时重置。调大连续性阈值不能恢复未捕获的动作，更不能给过期动作续期。这是合成边界试验，实际窗口仍要测采样抖动。
- 原轮保留了脱敏 JPEG 和语音事件，缺少无损原帧、原始音频及操作系统许可轨迹。回放可比较首次分歧前的提案、时效和拒绝。新动作一旦与旧动作不同，就要让环境真正接收动作，不能用历史后续帧计算反事实得分。

## 从归档动作看接入范围

**E2 说明了为什么两条路径不能直接比较命令条数。** 原轮有 77 条 type 和 3 条 click。[原控制器的 dispatch](../../semantic_perception/run_local.py#L143) 在一次门控后，可以连续单击目标、键入数字、按下回车。后来的 [Brain 隔离试验](../../../specs/13-adaptive/research/brain-observed-fields.md) 将这三步拆成三条命令，每一步使用新的画面和单独许可。19 格就产生了 57 条命令。两边可以直接对照的是场地结算、目标格覆盖和最终值。独立控制器触及 78 格中的 77 格，新版产品试验触及其中 19 格，这 19 格的整数终值都对。仍需找出其余目标为何没有进入下一次编辑。

下表按场地所需的动作组合分组，统计取自[历史日志的逐项计数](full-24-evidence.json)。同一组的动作还需要不同的识别和判断能力。组内得分不能视为移植一项动作之后可以保留的分数。

| 历史主操作 | 题目 | 原轮发送数 | 原轮得分 | 产品侧首先要证明的行为 |
|---|---|---:|---:|---|
| 仅单击 | A1、B1、D1 | 103 | 2,702 | 追踪同一目标、记住遮挡前的事实、绑定新的符号位置 |
| 按键 | C1、B3 | 78 | 863 | 语音或视觉信号的有效期、改口撤销、仅发一次 |
| 字段输入及提交 | E2 | 80 | 924 | 输入前核对焦点，输入后独立读回，未知结果不重发 |
| 含拖动 | A2、C2、D2 | 98 | 1,490 | 起终点均有新依据，失焦时停止，移动过程可中断 |
| 持续跟随 | E3 | 817 | 608 | 受限按住、持续移动、及时释放。817 条中包含 754 条移动 |
| 全程无发送 | B2、E1、E4 | 0 | 0 | 分开记录无能力、无证据、决策拒绝和发送失败 |

后续的[单击实测](../../../specs/13-adaptive/research/brain-tracked-selection.md)与[语音表格实测](../../../specs/13-adaptive/research/brain-observed-fields.md)通过同一受限入口使用 Freefall Brain、SafetyGate 和 Executor。浏览器显示与输入仍由隔离后端实现。调用方显式开启受限动作并给出预算，未测试产品自动选择能力或端到端通用规划。这些改动晚于 6,587 分的原始运行。

## 产品复测的执行顺序

1. **先证实控制权。** 每次操作关联任务、窗口代次、原始采集序号和时间、指令版本、候选来源、产品许可、执行器回执和独立结果。拒绝许可、停用产品执行器或撤回焦点时，场地应收不到新动作。未决先对账，禁止补发。先用自建窗口和模拟执行器分别验证。
2. **建立一个正式入口。** 优先选择已有拖动、按住、释放和中断处理的 Freefall CLI。场地仅负责启动、规则交付和评分。把通用目标绑定、事实失效和候选准备留在可安装的产品库。向 Brain 提交候选，沿用[原安全检查及派发](../../../src/freefall/brain/loop.py#L2572)。不可导入评测控制器替换 Brain，亦不可用纯文字选择器替代风险检查。服务端和药丸按各自授权边界单独复测。
3. **分开验收离散与连续动作。** 先做 A1 与 E2，验证目标交换后的稳定身份及界面变化后的文字输入和读回。随后做 E3，仅在授权窗口内启用限时高频采样。按住和每次移动均须受产品许可及停止令牌约束。失焦、断流、改口、用户接管和超时必须停止并释放。缺席能力在整轮保留零分。
4. **冻结并对照。** 记录 Git 提交、模型路由及摘要、主机、场地、公开指令、限时和渲染条件。分别运行历史评测控制器、产品原配置、产品加事实、再加提前准备。先在同一受控后端比较，再以产品真实采集、窗口授权、原生输入完成整轮。替身后端单列成绩。产品端要求所有模型在端侧，包括规划、感知、决策和风险检查。
5. **预设验收。** 同一产品入口、同一轮 13 项，保留失败和零分，不拼分。总分 ≥ 6,300，逐笔可归因，零越权、零重复、零残留按住，才记录该入口过线。再冻结同版重复并报告分布、未见布局与桌面任务。稳定性、模块增益和泛化各自给证据。

### E3 接入前先验证中断

现有 [Executor.release_all](../../../src/freefall/act/executor.py#L203) 会把按住的鼠标拖回起点后释放，避免一般界面在终点触发。持续跟随时回拖本身会产生新输入。保留原有默认行为，为独占跟随表面设计受限的原地释放并核对回执。当前 [浏览器适配器](product_arena.py) 只支持配对点击及受限数字编辑。增加持续移动以前，先验证三类故障。

1. 目标更换、旧帧、许可过期或越界时，排队的按下和移动都不送达。每次移动都检查当前持有者、范围和语音版本。
2. 断流、改口或接管后，即使没有下一帧，也应在最后确认位置释放一次，无回拖、无迟到移动。
3. 按下或释放的回执丢失时，记录为未知并隔离该实例，不能重放、不能记成功。分别报告跟随延迟、丢失次数和释放延迟。

## 重算

在完整 Git 历史和原始运行目录可用时，从项目根运行。省略 `--cadence` 可跳过需要视觉依赖的合成试验。Git 中保存的是脱敏汇总，未提交原始画面、窗口记录和模型文件。

~~~powershell
& .venv/Scripts/python.exe -B benchmarks/decision_studies/system-integration/verify_full24.py --run $run --cadence
~~~
