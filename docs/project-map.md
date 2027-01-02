# 项目入口与程序记忆

```mermaid
flowchart TD
    P["Windows 药丸 · 看屏"] --> D["轨迹 · 审核草稿"]
    P --> K["单技能 · 预览并运行"]
    P -->|勾选录制且任务核验通过| T[("desktop-traces.db")]
    T -->|空闲整理| D
    L[("desktop-skills.db")] -->|同应用模板查重| D
    L -->|同版本近期结果| K
    D -->|用户发布| L
    K -->|用户确认| C["原控制器、worker 与读回"]
    C -->|技能库更新调用结果| L
    W["独立终端 · 授权单窗录制"] --> M[("私有程序库")]
    M --> R["归纳、独立试验和审核发布"]
    R --> A["Advisor · 程序建议或守卫条件"]
    F["宿主 · 提供当前事实与已审映射"] --> A
    Q["专题 · 独立校准与题外证据"] --> V["程序记忆只读调度"]
    V --> H["隔离宿主复核与配对评测"]
    O["OSWorld 独立采集"] --> J["本机事件与宿主回执"]
    X["P0 来宾内的题外操作"] --> Y["同窗证据或独立文件读回"]
    Y --> Z["离线核对预定用例"]
    Z -->|诊断| P0D["保留单项证据"]
    Z -->|正式批次| P0A["完整复核 12 次"]
    P0W["定时变色窗口"] --> P0R["显示链路观察，零输入"]
    PMT["system_tests"] --> PMG["Windows 回归与 OSWorld 适配器离线检查"]
    B["合成归档样本"] --> G["OpenCode Go 盲测与本地规则对照"]
```

**从哪里开始**　要看日常使用，读[看屏指南](screen-control.md#pm-hints)。要接入另一个 Freefall 项目，先看下表的独立程序库和会话适配。两条路径分开保存数据。图中返回技能库的箭头是原有发布和回执写入。新增提示仅读取本机技能库。其他入口见[系统详细设计](system-engineering-design.md)和[阶段索引](../specs/README.md)。

[试点入口](../specs/15-procedural-memory/pilot-engineering.md)按版本冻结、校准和计数，只读调度由隔离宿主主动接入。[隔离数据](../specs/15-procedural-memory/pilot-results.md)单列，药丸配置不变。[主干系统回归](../benchmarks/procedural_memory/system_tests.py)覆盖 Windows 入口、隔离试点、留档证据及 OSWorld 适配器。[验收说明](../specs/15-procedural-memory/acceptance.md)区分可离线执行的检查与需要独立环境的实测。

[采集和后台归档验证](../specs/15-procedural-memory/trace-archive-check.md)有两条独立入口。真实来宾用固定动作检查 `record_step`，离线复核事件顺序。归档语义对照向指定模型发送内置合成片段。两条路径均不写产品库。

[P0 轨迹核验](../specs/15-procedural-memory/p0-results.md)另用 [p0_run](../benchmarks/procedural_memory/p0_run.py) 在每次新快照中交给 GTK 或 VS Code 适配器建立初态。宿主独占派发，[记录器](../benchmarks/procedural_memory/p0_ledger.py)保存未决标记和效果证据，[复核端](../benchmarks/procedural_memory/p0_audit.py)决定是否允许启动下一例。均不调用模型、评分器或用户桌面。

`--diagnostic` 将用例顺序和诊断标记写入独立目录，复核时也要指定此模式。正式批次只接受冻结的完整顺序。两种模式都等桌面会话就绪，要求 GTK 屏幕像素和同窗原生证据一致，或 VS Code 临时文件与对照文件的磁盘内容符合预期。

[p0_refresh](../benchmarks/procedural_memory/p0_refresh.py)复用隔离来宾的启动和 GTK 绘制，去掉点击处理器，另存 `refresh.jsonl`。该观察文件不进动作账本或评分。

| 入口 | 实际读取与使用 | 决定权 |
|---|---|---|
| [药丸看屏](../scripts/pill_screen.py) → 轨迹 → 审核 | [Trails](../scripts/screen_control/traces.py) 保管用户授权的本机样本。[只读提示](../scripts/procedural_memory/pill_history.py) 在当前应用已发布的有效版本中查找相同动作序列。 | 用户选择发布、丢弃或取消。取消会保留草稿。 |
| 药丸看屏 → 技能 → 选中名称，再点「预览并运行」 | [Library](../scripts/screen_control/skills.py) 绑定应用和版本。直接选择或匹配单个技能时，确认框可展示该版本最近至多 16 次调用中各结果的数量。别名归到同一版本。没有历史记录就不提示。 | 仍由用户确认，[控制器](../scripts/screen_control/loop.py) 选择和核验，[worker](../scripts/screen_control/worker.py) 复核派发。流程编排和端云协同没有新增提示。 |
| [Windows 单窗采集](../scripts/procedural_memory/windows_source.py)及[本机管理](../scripts/procedural_memory/__main__.py) | 使用另行指定的私有目录、已审配置、独立试验与明确授权。[发布器](../scripts/procedural_memory/release.py) 处理来源有效期、版本和撤回。 | 采集、发布分别授权，不自动与药丸互写。 |
| [Advisor](../scripts/procedural_memory/advice.py) 与 [Freefall 会话适配](../scripts/procedural_memory/freefall_bridge.py) | 调用方提供库身份、已审效果映射和当下事实。按版本返回程序建议或等待、停止条件。 | 适配器默认关闭。未自动注册到原生客户端、药丸或桌面执行器。 |

<a id="pm-config"></a>

## 配置与运行路径

```mermaid
flowchart TD
    A{"从哪里进入？"} -->|药丸看屏| B{"FREEFALL_PM_HINTS=0？"}
    B -->|是| C["沿用原审核或确认流程"]
    B -->|否| D{"当前操作"}
    D -->|审核轨迹| E["查相同步骤"]
    D -->|确认单个技能| F["查本版本近期记录"]
    D -->|流程或协同| C
    E --> G["有结果才附加提示"]
    F --> G
    G --> C
    A -->|独立程序库| H{"调用方式"}
    H -->|维护与发布| R["归纳候选，独立验证后审核"]
    H -->|明确授权录制| I["只观察指定单窗"]
    H -->|宿主查询| J["只读建议，不派发"]
```

| 条件 | 实际运行 | 不随之变化 |
| --- | --- | --- |
| 默认打开看屏 | 审核草稿时查重，确认单个技能时查近期结果。没有匹配或记录时不显示对应提示。 | 不启动独立采集、学习进程或 Advisor。 |
| `FREEFALL_PM_HINTS=0` | 两处提示跳过数据库查询。 | 应用身份复核、原菜单统计、授权、直接证据开关和结果核验照常工作。 |
| 勾选「仅记录下一次自主任务（本机）」 | 受支持且已核验的步骤进入药丸轨迹库。空闲整理可调用本机模型，发布仍需审核。 | 关闭提示仍能主动录制。不会写入独立程序库。 |
| 显式运行独立命令 | 指定专用目录。单窗采集需另行同意，用 `learn` 执行一次维护，或单独启动 `daemon` 定期维护。 | 药丸不自动装载已审程序。Freefall 适配器默认 `enabled=False`。 |

临时关闭提示时，先退出药丸，再在仓库根目录的 PowerShell 中运行以下命令。

```powershell
$env:FREEFALL_PM_HINTS = '0'
.\Freefall-Pill.cmd
```

恢复时在同一终端运行 `Remove-Item Env:FREEFALL_PM_HINTS` 后重启药丸。若授权时的应用已变化，重新打开看屏选择目标。

## 跨项目复用

- **可以复用**　[符号契约](../scripts/procedural_memory/contract.py)、[候选归纳](../scripts/procedural_memory/mining.py)、[发布与撤回](../scripts/procedural_memory/release.py)及[只读查询](../scripts/procedural_memory/advice.py)。用 `Binding` 固定经审核的效果与版本映射，用 `Facts` 提供本次核对的事实。程序建议和守卫条件可以分开查询。即使返回 `HANDOFF`，仍应检查 `guard_conditions`。
- **由宿主实现**　采集权限、目标身份、未决操作对账、重新观察、确认、派发和独立读回。Windows 药丸的提示依赖其本机技能表。Android、iOS 和鸿蒙还没有这条接入路径，需分别适配与验证。
- **核对版本**　[阶段 15](../specs/15-procedural-memory/spec.md)记录 `develop` 选入的能力。[验收记录](../specs/15-procedural-memory/acceptance.md)列出复现命令和未验项。`feat/procedural-memory-v1` 的完整执行器、调度实验和迁移包不在这次合入范围内。 本专题分支在此基础上保留[单独授权的 Windows 执行入口](procedural-memory-v1.md)和[专题实验记录](../specs/15-procedural-memory/topic-acceptance.md)，不改变药丸默认调度。
