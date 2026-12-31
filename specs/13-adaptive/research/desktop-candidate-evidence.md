# 已批准的单窗操作在选择前核对当前事实

## 要验证什么

[系统接入方案](system-integration.md)把窗口授权、动作和读回保留给已有执行器。[第一阶段](desktop-observation-shadow.md)发现目标明确时也可能读到不同帧的 UIA、OCR。原先开启观察计数不改变选择。先检验一个更小的决策问题：当前目标证据能否交给选择器，还是应再观察一次？

本实验只对原本已经唯一、可用、经用户确认的步骤生效。复用两条桌面路径和 Arena 都使用的 DecisionMemory 的直接观察结果，禁止根据历史召回恢复候选。保留既有模型、模型字段、采样频率、权限、输入执行器、动作账本和独立终态检查。实验不涉及语音、预编码或连续鼠标控制。

## 约束与退出

- 默认关闭。药丸用单独的 `FREEFALL_REQUIRE_DIRECT_CONTROL=1`，Adaptive 用 `require_direct=True` 和自有窗口入口 `--require-direct`。原 `FREEFALL_CONTROL_FACTS=1`、`record_facts=True` 保持只统计。新模式记录器无法工作时拒绝使用本次候选。
- 模型选择前，要求 UIA 与当前窗口帧同源同序同采集时间。OCR 目标还要求 OCR 也对齐。只采用采集后 150 ms 内成功写入的事实。该限制用于发布候选。模型返回仍检验版本、现场条件和原有时间限制。不得把历史存活期当作动作许可。
- 仅当采样戳合法但来源较旧，或发布迟到时，可在本次候选选择前同步请求一次新观察。补采采用新时间下界，OCR 目标要求刷新 OCR。新样本须来自同窗同代次，序号和时间前进，矩形、元素身份、来源和局部像素不变。保留各自原有的绑定、前台和命中检查。预期效果提前出现则停止。缺戳、混乱时间、换目标、歧义、错误、停止、未决动作均不可借补采绕过。
- 未取得依据时药丸不调用选择模型，Adaptive 不提供 ACT。已领取的动作、拒绝的许可或未知结果均不可触发补发。任何一次错误派发、重复派发或错误确认都要求关闭实验。保留原观察模式的故障隔离和隐私边界。

## 预设验收

关闭、只统计、要求直接观察三组对照。覆盖缓存恢复、持续错帧、时钟和身份异常、终态提前出现、正常核验、失焦、取消、回执不明。检查选择输入、读取次数、派发次数、账本和任务终态。分别报告离线替身、本机模型、自建可见窗口和独立评测集覆盖的范围。不能把少发一个无效请求解释为任务成功率提高。Arena 的 13 项必须另行从产品入口复测。

## 实装和证据

2026-12-31，基于 develop `f713b25`。当前接通的是**直接观察能否交给选择器**这一项判断。没有迁入 Arena 自身的交互策略、持续跟踪或投机推理。产品入口的 Arena 总分继续标记为未知，见[整轮归因](../../../benchmarks/decision_studies/system-integration/EXECUTION.md)。

- [采样检查](../../../scripts/screen_control/evidence.py)使用[本次写入结果](../../../scripts/adaptive/observation_memory.py)。同序异时、时间方向矛盾、来源不明和记录器故障均不给候选。判别结果只影响本次选择，原始图片和控件内容不进入记忆。UIA 的时间戳沿用发起 UIA 查询的那帧，无法保证两个采集设备物理同时取样。
- [药丸入口](../../../scripts/pill_screen.py)在用户确认后为单次操作序列建立内存记录器。[Controller.perform](../../../scripts/screen_control/loop.py)在本机 4B 选择前使用这份判断。必要时重新生成候选并核对同一目标。选择后的重新取景、授权、派发、账本和读回仍走原路径。
- [RealAdapter](../../../scripts/adaptive/real_adapter.py)在一次 change 内完成取证，补采禁止隐式再走一次 OCR 回退，防止跳过已消失的目标。[Runtime](../../../scripts/adaptive/runtime.py)用本次发布的快照查询 ACT 可用性。需要显式 observe 才能把新绑定交给运行时。没有动作选项时仍可由模型选择 OBSERVE，产生一次新的观察请求。没有自动循环、补点或重发未知动作。
- 候选发布和派发时效分开。150 ms 的事实写入窗口不会延长 30 秒的原始单窗绑定上限。两次 permits、取消令牌及独立终态核验保持有效。原来的只读模式不因记忆失败而取消原本合法的动作。

### 真实本机 Qwen，模拟窗口和输入

[对照程序](../../../benchmarks/decision_studies/system-integration/control_evidence.py)与[18 条原始计数](../../../benchmarks/decision_studies/system-integration/control-evidence.json)。给两条路径相同的单步 Run → Ready，保持目标身份和图像内容稳定，仅人为设置 UIA 采集戳。每个条件各运行一次。复用真实控制器、模型选择和临时 SQLite 动作账本，窗口、系统命中、输入及操作效果由测试替身提供。药丸调用 Controller，未启动外层确认界面。Adaptive 直接提供相同的受信检查点，实际请求 Qwen 的角色仅为 Executor，观察一个 tick。

| 采样条件 | 关闭与只统计，两组表现相同 | 药丸要求直接观察 | Adaptive 要求直接观察 |
|---|---|---|---|
| 首帧错位，第二帧对齐 | 两条路径均发送一次并核验 | 增加一次读取，4 次读取、1 次发送，核验通过 | 增加一次读取，6 次读取、1 次发送，DONE |
| 第三次读取才恢复 | 两条路径均发送一次并核验 | 2 次读取后拒绝，未选控件、零发送 | 不提供 ACT，Qwen 选 OBSERVE，第 3 次读取可见，仍为 READY，零发送 |
| 持续错位，读回也无可靠时间 | 两条路径均发送一次，读回不成立，保留未决记录 | 2 次读取，未选控件、零发送 | 不提供 ACT，Qwen 选 OBSERVE。两次观察各含一次补采，共 4 次读取，零发送 |

持续错位时旧路径的结果是未核实，不能断言点错了目标。第三次读取才恢复的例子显示直接观察要求会增加拒绝或推迟执行。保持默认关闭。后续优先在真实窗口测不同来源的晚到分布、丢失的有效操作和多读成本，再决定是否需要按来源调整观察时机。

### 实际窗口和回归

本轮真实自有临时窗口入口的开启组与关闭组各尝试一次，分别在复查时只有 750 ms 和 484 ms 的空闲时间。两次都未满足 5 秒要求，入口返回 blocked，未创建测试窗口，均提交 0 次。未尝试激活或解锁桌面。合成 OCR 加载检查通过。此前[只统计的成功例](desktop-observation-shadow.md)不计为此次开启组通过。

新增测试首先在未实现选项时失败。复核另外复现了隐式第三次取景、互相矛盾的来源戳、无记录器仍提供动作和未发布的新绑定导致旧上下文误获 ACT 的问题。修正后运行 Windows 全量，809 项和 181 个子测试通过，4 项依赖 Bash 跳过。详见[药丸测试](../../../scripts/test_desktop_loop.py)和[Adaptive 测试](../../../scripts/test_adaptive_real_adapter.py)。

### 项目三层对照

[逐层摘要与记录摘要值](../../../benchmarks/decision_studies/system-integration/control-regression.json)。这些既有评测驱动不调用上述选择检查。它们只能检查原有评测表现，不能用来计算本次模块增益。使用本地的可选桌面评测安装，未提交场地和镜像。

| 层级 | 对照结果 | 覆盖范围 |
|---|---|---|
| L0 单图定位 | 两次均命中 1/29，14 次放弃 | OSWorld-G 前 10 张图的 lexical 策略，逐条仅耗时不同，无目标拒绝样本为 0 |
| L1 时序 | 两次合成事件均为 10 次命中、0 误报、0 漏报 | ChangeStream，另含 5 段 Arena 回放共 3,226 帧，逐条除耗时外相同。合成命中率不适用于回放 |
| L2 任务 | Lite.OSWorld 的 VLC 和 VS Code 两项，均为 0/2 | 两次均为相同任务、模型、8 步预算和 visible 配置，每题空操作 0、参考操作 1、模型 0，环境均完成清理 |

L0、L1 在本次修改前后同机各跑一次。L2 基线复用 `02aff3f` 的既有实测，变更后在 `f713b25` 工作目录重跑。两轮 L2 归档源文件仅 visible_policy.py 不同，新增可选的策略入口，本轮没有指定替代策略。它是独立评测的回归参考，不具备完全相同源码的因果对照条件，不能与正式 OSWorld-Verified 成绩换算。

### 复测命令

使用隔离临时目录、具备 Windows 项目依赖与 pytest 的本机环境。Qwen 对照只连接已启动的本地服务，不会启动服务或操作桌面。两条自有窗口命令另需空闲、解锁的交互桌面，须分别独立启动。

~~~powershell
$env:PYTHONPATH = "$PWD/src;$PWD/scripts"
$env:PYTEST_ADDOPTS = "--basetemp=.scratch/direct-$([guid]::NewGuid())"
& .venv/Scripts/python.exe -B scripts/check_long_tasks.py --full
& .venv/Scripts/python.exe -B benchmarks/decision_studies/system-integration/control_evidence.py --real-qwen
& .venv/Scripts/python.exe -B scripts/smoke_adaptive_real.py --load
& .venv/Scripts/python.exe -B scripts/smoke_adaptive_real.py --live-fixture --require-direct
& .venv/Scripts/python.exe -B scripts/smoke_adaptive_real.py --live-fixture
~~~
