# 13 自适应任务执行验收

在 Windows / Python 3.13 环境以 `scripts/check_long_tasks.py --full` 运行离线用例。也可直接运行 `python -m pytest scripts/test_adaptive_broker.py scripts/test_adaptive_runtime.py scripts/test_adaptive_scenarios.py scripts/test_adaptive_e2e_offline.py`。除离线端到端用例只写临时目录 TXT 外，其余副作用样本只修改 Fixture 的内存状态。

| 验收 | 规格 | 给定、操作与可观测结果 |
| --- | --- | --- |
| A13.1 | P13.4 | 用屏障卡住首个 Planner，再排队 Planner 与 Executor。最大重叠请求数为 1，下一请求是 Executor。同角色 FIFO，旧请求取消或超时不能交付可用结果。 |
| A13.2 | P13.1 / P13.5 | 固定 Planner 在途，Runtime 仍可等待、派发授权确定性动作、读回、处理观测和改口。独立覆盖 goal、plan 和 event 版本变化，旧建议无法发布或覆盖新计划。 |
| A13.3 | P13.5 / P13.7 | Planner 在途时提交停止，模型继续阻塞，Runtime 已封住派发且能读回此前发出的动作；停止后的副作用增量为 0。 |
| A13.4 | P13.2 / P13.6 | 在核验过的前缀之后插入或替换后缀，保留历史与未删除动作的逻辑 ID。拒绝未核验期间的指导、历史锚点、禁用能力、错配验证器和过期指导。Planner 结果须显式采用。 |
| A13.5 | P13.1 / P13.3 | 验证七种决策范围、动作与选项对应关系、未注册选项、额外字段、过期选择及无法绑定目标的请求。非法案例的派发数为 0。 |
| A13.6 | P13.7 | 模拟重复、无关、未知或超时回执以及 ACK 后读回不符。未确认动作禁止重派发；成功需要独立读回，且并发副作用动作上限为 1。 |
| A13.7 | P13.8 | `python scripts/smoke_adaptive_dual_role.py` 走完整 Planner 建议、采用、Executor 决策、Fixture 回执和读回链。`--real-qwen` 可改用已运行的本机 Qwen。记录各角色耗时及实际状态，锁屏时桌面路径保留为未验证。 |
| A13.8 | P13.9 | 对注册工具提交合法 CALL 和非法参数变体。模拟过期快照、越界、控件命中或补丁不符、前景/进程变化、禁用/密码控件和未授权文本槽，检查非法输入零派发。 |
| A13.9 | P13.10 | 完整宏必须依次产生三个各自读回核验的子步。延迟确认期间无下一步。分别插入失败、未知、停止和改口，确认无后续派发、无子步重放。 |
| A13.10 | P13.11 | `scripts/test_adaptive_e2e_offline.py` 以本机回环固定检索页和临时目录执行七拍任务：完整流程经 Planner 建议、采用、Executor 决策、逐步回执与独立读盘得到 DONE，文件内容含来源行且仅写入一次；目标文件已存在时进入 CLARIFY 且原内容不变、零保存派发；保存回执未知时进入 UNKNOWN、仅一次保存尝试、不继续重开。 |

## P13.8 真实桌面验收

| 验收 | 操作和判据 |
| --- | --- |
| 授权与模型 | 使用受控 View、worker 和双角色 broker 运行真实 adapter。未确认、模型增参或 CALL、冒用目标或槽、顺序错、禁止能力均零派发。检查两角色上下文与 Schema，禁止泄漏文本、画面或坐标。 |
| 重接地与拒绝 | 覆盖身份、前景、时钟、版本、矩形、控件替换/重复/禁用、遮挡、像素、焦点、密码、非空、长度、不可打印、敏感及风险。UIA 拒绝不可用 OCR 绕过，OCR 需同帧且唯一。 |
| 异步与独立核验 | 卡住派发时仍可 pump 和停止，同一 ID 只能完成一次。对照 sent、verified、blocked、unknown、异常、超时、伪 ACK、读回不符和终态漂移。检查派发数、Journal、账本和不重试。 |
| 隔离实测 | 显式启用临时 Win32 fixture 和本机 Qwen，验证原生 Edit 键入、UIA 调用及 OCR 目标点击，独立检查输入、终态和次数。锁屏、无前台、桌面忙或服务不可用时不派发。真实应用不计入该项。 |

## Windows 试验记录

- Python 3.13.13。规格写入后先运行定向用例，因 `adaptive` 包尚未实现，测试收集退出 1。实现后运行 `.venv/Scripts/python.exe -m pytest -p no:cacheprovider scripts/test_adaptive_broker.py scripts/test_adaptive_runtime.py`，63 项通过，退出 0。
- `.venv/Scripts/python.exe scripts/check_long_tasks.py -k adaptive` 退出 0，63 项通过，270 项未选中，确认 QUICK 已收录新增测试。
- `.venv/Scripts/python.exe scripts/smoke_adaptive_dual_role.py` 退出 0。fake Planner 和 Executor 都返回有效决策，Fixture 逐步核验移动、点击、输入，最终状态为 DONE。模拟耗时只反映测试流程。
- `.venv/Scripts/python.exe scripts/smoke_adaptive_dual_role.py --real-qwen`：Codex 沙箱内首次因无法读取本机服务密钥 PermissionError 退出 1；本机直接运行首次恰逢模型 600s 空闲休眠唤醒，25s 超时退出 1（超时已调至 60s）；唤醒后重跑退出 0：Planner 1926ms、Executor 1595ms，`ui.move_click_type` 三个子步均独立读回核验，状态 DONE。真实模型决策已验证；锁屏环境下的真实桌面交互仍保留为未验证。
- FULL 首跑使用系统默认的 pytest 临时目录，因 Windows 权限拒绝退出 1，267 项通过，358 项在 setup 报错，4 项跳过。设置 `$env:PYTEST_ADDOPTS = '--basetemp=.scratch/adaptive-full-01'` 后执行 `.venv/Scripts/python.exe scripts/check_long_tasks.py --full`，退出 0，627 项和 150 个子测试通过，4 个 Bash 用例按 Windows 条件跳过；最终本机复核退出 0，628 项和 150 个子测试通过（含新增 UTF-8 超时/记录调整后的 63 项 adaptive 用例）。
- 新增场景用例 `scripts/test_adaptive_scenarios.py` 3 项：改口/停止与在途回执、受控工具参数拒绝（含失焦预检）、三步宏成功与第二步未知不重放。定向 `scripts/test_adaptive_scenarios.py` 3 项通过，adaptive 合计 66 项通过，退出 0；FULL 复核 631 项和 150 个子测试通过，4 个 Bash 用例跳过，退出 0。
- 离线端到端场景 `scripts/test_adaptive_e2e_offline.py` 3 项通过（完整归档、目标已存在询问不覆盖、保存回执未知不重放），adaptive 合计 69 项通过，退出 0；FULL 复核 634 项和 150 个子测试通过，4 个 Bash 用例跳过，退出 0。
