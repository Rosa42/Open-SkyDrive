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

### 2026-12-29 · P13.8 真实适配器

基线 `develop@2a80ee6`，Windows 64 位，Python 3.13.13。此轮使用已部署环境，未重启模型服务。旧记录中成功的本机模型请求不能代替本次实测。

| 环节 | 证据与结论 |
| --- | --- |
| 规格与红灯 | 先提交规格 `373ee8e`。新增契约用例后首次定向收集退出 1，报 `ModuleNotFoundError: adaptive.real_adapter`，测试提交 `922650e`。 |
| 离线集成 | 首轮 132 项通过。新增边界用例后 6 项失败、142 项通过，修复确认顺序、独立终态、UIA 单独可用、视觉目标所属窗口、Journal 占用及测试替身后 148 项通过。首次 FULL 退出 0，713 项和 150 个子测试通过，4 项跳过。 |
| 最终拒绝矩阵 | 再加前台互斥、完整控件像素、原生读回和 OCR 结果用例，2 项失败、156 项通过。修正前台互斥拒绝分类和中心采样遗漏的控件边缘变化。最终定向退出 0，158 项通过，5.11 秒。其中 89 项为新增用例，未注入真实键鼠。实现 `9192485`，独立脚本 `aa3f0d2`。 |
| 最终 FULL | 退出 0，723 项和 150 个子测试通过，4 项因 Windows 环境跳过（tests/test_e2e_real.py 第 157、565、599、660 行 Bash 依赖），耗时 176.08 秒。 |
| 组件加载 | 仅加载 UIAutomationCore.dll 并创建 IUIAutomation，退出 0，696 ms。两次 `--load` 退出 0，固定版本本机 PP-OCR 对内存合成的 Launch 通过唯一匹配与置信度检查，首次和复测耗时 3227 / 1574 ms。未取用户画面。 |
| 双角色内存 Fixture | 既有 fake smoke 退出 0，DONE，移动、点击、输入分别核验。用 `--real-qwen` 单独探测退出 1，读取本机服务密钥时发生 PermissionError，未发出模型请求。无本轮真实推理时延。 |
| 临时 Win32 窗口 | 两次 `--live-fixture` 启动检查均退出 2。WTS 会话 active，SessionFlags 为 0，unlocked 为 false，前台句柄为 0。同会话有 LockApp 和 LogonUI。创建窗口 0 次，派发 0 次，可计时的隔离任务 0 个，成功率和目标时延均无样本。 |
| 未验证项 | 尚未验证真实 Qwen 双角色和临时窗口的 UIA、OCR、SendInput、独立终态读回闭环。P1 可点击点回退、P0 填写和动态焦点变化也没有此轮真机覆盖。未授权、未操作真实业务应用。 |

复现时在仓库根使用 PowerShell。每个 basetemp 必须是此次运行的专用目录。以下命令中的定向命令为最终复测命令，首次红灯另加了 `-q`。首次 FULL 使用 `.scratch/adaptive-real-full`。

```powershell
$env:PYTHONUTF8='1'
$env:PYTHONPATH="$PWD\scripts;$PWD\src"
$env:PYTEST_ADDOPTS='--basetemp=.scratch/adaptive-real-target'
$files=(Get-ChildItem scripts/test_adaptive_*.py).FullName
.\.venv\Scripts\python.exe -m pytest -p no:cacheprovider --tb=short $files
$env:PYTEST_ADDOPTS='--basetemp=.scratch/adaptive-real-final'
.\.venv\Scripts\python.exe scripts\check_long_tasks.py --full
.\.venv\Scripts\python.exe scripts\smoke_adaptive_dual_role.py
.\.venv\Scripts\python.exe scripts\smoke_adaptive_dual_role.py --real-qwen
.\.venv\Scripts\python.exe scripts\smoke_adaptive_real.py --load
.\.venv\Scripts\python.exe scripts\smoke_adaptive_real.py --live-fixture
```

最后一条命令仅授权脚本自建窗口。需要可交互且空闲至少 5 秒的桌面和可访问密钥的已运行本机服务。脚本使用既有 `smoke_desktop_loop.target(False)`，不以辅助点击争取前台。先检查 Planner 的完整顺序，再逐步由 Executor 选择 ACT。预期为原生 Edit 键入（UIA + P2）、Run（UIA + P0）、Launch（OCR + P2）。要求三个独立 verified、Journal 无未决、终态 DONE，另由 fixture 核对文本、Finished 和各一次点击。成功记录各角色 queue_ms / inference_ms、派发后等待和核验 steps_ms、提交目标至终态 goal_ms。任一条件不满足不补发。

## 历史 Windows 试验记录

- Python 3.13.13。规格写入后先运行定向用例，因 `adaptive` 包尚未实现，测试收集退出 1。实现后运行 `.venv/Scripts/python.exe -m pytest -p no:cacheprovider scripts/test_adaptive_broker.py scripts/test_adaptive_runtime.py`，63 项通过，退出 0。
- `.venv/Scripts/python.exe scripts/check_long_tasks.py -k adaptive` 退出 0，63 项通过，270 项未选中，确认 QUICK 已收录新增测试。
- `.venv/Scripts/python.exe scripts/smoke_adaptive_dual_role.py` 退出 0。fake Planner 和 Executor 都返回有效决策，Fixture 逐步核验移动、点击、输入，最终状态为 DONE。模拟耗时只反映测试流程。
- `.venv/Scripts/python.exe scripts/smoke_adaptive_dual_role.py --real-qwen`：Codex 沙箱内首次因无法读取本机服务密钥 PermissionError 退出 1；本机直接运行首次恰逢模型 600s 空闲休眠唤醒，25s 超时退出 1（超时已调至 60s）；唤醒后重跑退出 0：Planner 1926ms、Executor 1595ms，`ui.move_click_type` 三个子步均独立读回核验，状态 DONE。真实模型决策已验证；锁屏环境下的真实桌面交互仍保留为未验证。
- FULL 首跑使用系统默认的 pytest 临时目录，因 Windows 权限拒绝退出 1，267 项通过，358 项在 setup 报错，4 项跳过。设置 `$env:PYTEST_ADDOPTS = '--basetemp=.scratch/adaptive-full-01'` 后执行 `.venv/Scripts/python.exe scripts/check_long_tasks.py --full`，退出 0，627 项和 150 个子测试通过，4 个 Bash 用例按 Windows 条件跳过；最终本机复核退出 0，628 项和 150 个子测试通过（含新增 UTF-8 超时/记录调整后的 63 项 adaptive 用例）。
- 新增场景用例 `scripts/test_adaptive_scenarios.py` 3 项：改口/停止与在途回执、受控工具参数拒绝（含失焦预检）、三步宏成功与第二步未知不重放。定向 `scripts/test_adaptive_scenarios.py` 3 项通过，adaptive 合计 66 项通过，退出 0；FULL 复核 631 项和 150 个子测试通过，4 个 Bash 用例跳过，退出 0。
- 离线端到端场景 `scripts/test_adaptive_e2e_offline.py` 3 项通过（完整归档、目标已存在询问不覆盖、保存回执未知不重放），adaptive 合计 69 项通过，退出 0；FULL 复核 634 项和 150 个子测试通过，4 个 Bash 用例跳过，退出 0。
