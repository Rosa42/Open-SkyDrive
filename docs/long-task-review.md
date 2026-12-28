# 长程任务与离线回归

后续的[总体设计与感知方案对照](system-trade-study.md)用同一组短任务、长任务和事件丢失场景检验了编码轮次的结束判据。

基线为 Open-SkyDrive `develop` 的 `9fbf59f` 和 openJiuwen [computer-use 的固定版本](https://github.com/openJiuwen-ai/computer-use/tree/0f3daaae03bba12aac3d78c89679f51e3bdda9b2)。三个审查 agent 分别读了两仓的执行、调度、评测代码。本文把从源码推断的风险与实际跑过的用例分开列出。

**推荐让本地程序保存进度并判定每一步能否继续。** 4B 只选技能、提取工单号、解释当前阻塞点。云端在没有匹配技能或步骤失败时提出新的计划。模型的“已完成”、过期画面和发送成功回执都不能直接触发下一次写入。首次实接优先做只读工单和 CI 查询，再接草稿查询，最后才开放创建草稿。

## 复测入口

在仓库根目录用 PowerShell 运行。要求 Git 和项目 Python 环境。新机器需要安装项目的 dev、research 依赖。本机若运行环境没有 pytest，入口会用 uv 已缓存的 pytest 9.2.0 离线运行，不改药丸环境。

```powershell
.venv\Scripts\python.exe scripts\check_long_tasks.py
.venv\Scripts\python.exe scripts\check_long_tasks.py --list
.venv\Scripts\python.exe scripts\check_long_tasks.py --repair -k "worker_dies or concurrent or disposable"
.venv\Scripts\python.exe scripts\check_long_tasks.py --full --junitxml .scratch\long-tasks-full.xml
```

[运行器](../scripts/check_long_tasks.py) 透传 pytest 退出码。默认测关键路径，`--repair` 只跑工单，`--full` 增加相邻测试文件。机器读取结果时要保留失败、跳过和无结果，不能把未运行计作成功。

| 核心用例 | 数量 | 如何判定 |
|---|---:|---|
| [修复工单](../tests/test_repair_workflow.py) | 54 | 绑定身份和提交，核对事件顺序、状态版本、返回的写入意图数、重开数据库后的结果 |
| [百度调研和 Excel](../scripts/test_research_flow.py) | 9 | 使用模拟浏览器、HTTP 和模型响应，执行真实路由、解析、生成、发布和读回。核对仓库、许可、证据、链接、降级说明与停止边界 |
| [药丸焦点与双击](../scripts/test_pill_trace.py) | 8 | 用替身拦截 SendInput。控件变更后禁止回车，第二次点击必须落在相同进程、窗口、位置和时限内，允许抬键清理 |
| [输入分块](../tests/test_windows_input.py) | 5 | 对边界前后的汉字和代理对输入真实 CRLF，检查仅生成一次 Return 按下与抬起 |
| [多步骤评分](../tests/test_e2e_real.py) | 7 | 失败陈述只关联同一分句。规则通过、独立终态通过、缺少证据、明确未完成子项分别统计 |

本机 Windows 实测核心 **83 通过**。扩展集包含核心集，**364 通过、4 跳过、0 失败**，另有 33 个子测试通过。跳过项为依赖 Bash 的旧测试。用例数含参数化边界和拒绝路径，不代表能独立完成 83 种任务。未测真实桌面、在线工单、模型推理、远端 CI 或创建 PR，也没有运行整个仓库的所有测试。

## 工单如何跨进程推进

[RepairJournal](../src/freefall/tasks/repair.py) 是独立的 SQLite 状态机，尚未接到常驻药丸。它与 [TaskStore](../src/freefall/tasks/__init__.py) 分开，现有任务库无需迁移。调用方传入已经核验的事件。只有当 `apply` 成功返回非空 `intent` 时，才有一次新的动作可供执行。[阶段 12 独立 CLI](../specs/12-pilot/acceptance.md)已加入 GitHub、Codex 和工作流适配。旧阶段的离线统计仅供历史对照。

| 进度 | 必要条件 | 缺证据时 |
|---|---|---|
| FETCH → PREPARE | 工单 ID、版本、项目、分支和会话范围已绑定，收到工单读取结果 | 保持原阶段。跨工单回执不消耗合法事件 ID |
| PREPARE → WAIT_AGENT | Git 给出基线提交，登记一次 start_agent | 重投不会再次启动。需要补充信息则进入 WAIT_INPUT，只能按同一 run 和版本恢复 |
| WAIT_AGENT → CHECK_DIFF → TEST | 指定会话和轮次结束，Git 确认有不同于基线的提交 | 文本、屏幕提示和空变更都不能跳过检查。提前到的 CI 结果暂存，在确认提交的同一事务内重放 |
| TEST → REVIEW → CHECK_REMOTE | 同一提交、测试套件、批次和序号通过，收到对应批准 | 新测试开始即撤销旧批准。同批次失败优先，旧绿灯不能覆盖新失败。提交变更后需重新绑定 |
| CHECK_REMOTE → RECONCILE | 当前状态版本对应的查询确认未找到草稿。登记一次 create_draft | 已存在且匹配的草稿可直接核验。两个执行器竞争时，同一仓库、源分支、目标分支只发出一次创建意图 |
| RECONCILE → DONE 或 INSPECT | 平台读回与任务标识、提交、批次、版本及已知 PR 号都相符 | ACK、超时或暂时查不到都不会重建。写入后才取消、换提交或 CI 变化时，查到记录也只转人工复核 |

**验证深度**　一次测试在临时 Git 仓库中创建有缺陷的函数，切修复分支，运行失败断言，写入预设修复并提交，确认仅预期文件变化，重新测试通过，最后从模拟平台的独立文件读回草稿。另一个用例让子进程在登记创建意图后立即退出，重开数据库再投递事件。还有并发领取、SQLite 写入失败回滚和 128 条干扰帧用例。干扰帧只测状态保持，未测模型上下文窗口。

**接入约束**　回执来源由登记的适配器核对。工单与仓库必须先由可信配置或 API 绑定。真实 Git 需查非空差异和分支归属，CI 序号需来自同一套件的可靠排序，草稿需核对平台 ID、状态和任务标记。禁止把模型 JSON、OCR 或网页文本直接喂给 `apply` 作为受信回执。当前只保证同一个 SQLite 文件内不重复授予创建意图。进程在登记和实际写入之间退出时，保留待核验状态，可能需要人工解除。尚无自动轮询、分布式互斥、分支复用解锁或外部恰好一次保证。

## 从 openJiuwen 继续吸收什么

| 优先级与依据 | 这次处理 | 还需验证的场景 |
|---|---|---|
| P0 [动作登记与复核](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/computer_use_engine/compile/verification.py#L52-L89) | 在工单流程内分开登记、回执与读回。调研在搜索、取证、总结和导出前检查停止，保存后才收到停止时保留文件回执 | [现有通用例程](../src/freefall/server/routines.py#L162-L170) 最后一步仍可能在 ACK 后结束。应投递操作前采集的迟帧、“未保存”、旧版本“已保存”、正确新版本四种证据，只有最后一种可完成 |
| P0 [输入接收者](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/computer_use_engine/interaction/write/resolution/passes/validate_current_receiver.py#L24-L47)、[指针接收者](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/os_adapter/windows/Sources/Control/NativePointer.cs#L504-L568)、[文本边界](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/os_adapter/windows/Sources/Control/VirtualInput/TextBoundary.cs#L11-L30) | 修复 [连续文本后的回车和双击](../scripts/pill_focus.py)、[跨块 CRLF](../src/freefall/act/events.py) | 批准时为控件 A，首字前同窗变成 B。应阻止首字。当前保护依赖可用的控件标识，无法识别同一 HWND 内所有自绘控件，复合快捷键也需另测 |
| P0 [隔离观察进程](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/os_adapter/windows/Sources/Runtime/NativeIsolatedRuntime.cs#L559-L629) | 审查发现 [焦点查询](../scripts/pill_trace.py#L58-L75) 仍是同步操作 | UIA 子进程卡死时切换代次，丢弃迟到结果。3 FPS 观察只更新快照，截图降级只用于定位，不能凭旧树授权写入 |
| P1 [子任务参数](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/computer_use_agent/routing/router.py#L135-L145)、[排序公式](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/computer_use_agent/routing/scorer.py#L49-L65) | 用固定任务范围限制跨仓库回执。路由分数含探索奖励，不宜当作置信概率 | 工单实际返回仓库 B、父参数带仓库 A 时只能使用 B。缺少 B 就暂停。对一万条中文技能先做相关性过滤，再给 4B 至多 10–20 条候选。零匹配应拒绝派发 |
| P1 [验收样本隔离与登记](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/computer_use_engine/programs/admission.py#L180-L228)、[观察判定](https://github.com/openJiuwen-ai/computer-use/blob/0f3daaae03bba12aac3d78c89679f51e3bdda9b2/computer_use_agent/routing/router.py#L411-L419) | [评分器](../scripts/e2e/outcome.py) 新增 strict_passed、strict_unknown、reported_incomplete_parts。分句匹配仍属启发式判断 | 同一操作轨迹改写的问题留在同一数据集，开发样本和验收样本分开。禁止以空期望或简单子串判断业务成功。加入“未保存”含“保存”的反例 |
| P1 [调研引用](../scripts/research/sources.py#L82-L125) | 可在测试中从实际文件读回证据和链接，未增加线上 GitHub 调用 | 目前链接指向 HEAD。后续冻结提交、文件路径、原始行号和内容摘要，变更 HEAD、重排或删除文档后验证不会把摘要挂到另一仓库。药丸重启后还需要产物登记表 |

建议试运行先统计 **严格完成率、误报完成数、重复写入数、恢复成功率、首个有效动作 P95**。未执行和待核验单列。上述离线通过率不能推算在线成功率或模型延迟。

## 审查分工和复核方式

| 角色 | 权限与工具 | 模型 | 退出条件 |
|---|---|---|---|
| 调度与恢复 | 只读两仓及旧工单实验，源码搜索 | 会话默认 | 给出乱序、重启、丢回执的触发序列 |
| 桌面执行 | 只读 Windows 输入、焦点、观察与例程 | 会话默认 | 给出错误接收者和终态误判的复现条件 |
| 技能与评测 | 只读路由、历史、准入和现有评分脚本 | 会话默认 | 给出负例、候选失配与统计偏差 |
| 主代理 | 本仓实现、临时数据库和临时 Git、pytest、Ruff | 会话默认 | 独立复核，记录验证范围和遗留缺口 |

三项审查按代码边界并行启动，过程中回传路径、反例和期望。只读审查不启动桌面或外部服务。证据不全时回到原文件复核，需真实写入的场景停在模拟边界。三项审查均已返回，测试使用临时目录，保留的 JUnit 报告位于 Git 忽略的 `.scratch` 目录。
