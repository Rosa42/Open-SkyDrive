# P0 实施记录 · 一次输入之后怎样确认效果

**VS Code 首次完成独立保存核验。GTK 仍未通过，P1 暂不开放。** 目标文件按预期写入，同名对照未动，前后截图摘要相同。反过来，GTK 点击后截图摘要变化、原生标题变化，预期颜色仍未显示。两次诊断说明，单看截图摘要会漏掉真实成功，也会误认未核验的动作。

```mermaid
flowchart TD
    R{资源空闲且批次未变} -->|否| H[停止本次推进]
    R -->|是| B[独立快照，登记尝试并验证初态]
    B --> C{焦点和目标实例一致}
    C -->|否| N[只读复查，零输入]
    C -->|是| D[登记未决，派发前再次核对]
    D -->|变化或断写| H
    D -->|一致| E[只发送一次，记录命令回执]
    E --> G[GTK 窗口、原生点击次数和屏幕颜色]
    E --> F[VS Code 目标文件和对照文件]
    G --> V{效果证据是否齐全}
    F --> V
    V -->|是| Y[确认成功]
    V -->|否| U[到期仍未知则保留未决]
    N --> A[关闭来宾，另启进程从原始记录复核]
    Y --> A
    U --> A
    A -->|缺证或与预期不符| H
    A -->|符合预期| T{清单模式}
    T -->|单项诊断| D1[只报告所选用例，禁止放行]
    T -->|正式验收| T1[按序复核，满 12 次才评估 P1]
    R -->|仅诊断显示，空闲时另开| W[定时变色，零输入]
    W --> X[比较窗口、根窗口和截图，独立存档]
```

## 第一轮现场证据

试验在 Windows 宿主串行启动 OSWorld-Verified 的 Ubuntu 快照。只使用题外 GTK 窗口和临时文档。没有加载评测题，没有让模型作决策，也没有调用云端归档或向技能库写入经验。以下时间从各试次开始计到退出，批次开始前的镜像校验另计。

| 记录 | 现场操作与观察 | 结论 |
| --- | --- | --- |
| [D0](../../benchmarks/procedural_memory/results/osworld_trace_pad_d0/host.json) · 118.47 秒 | 旧探针收齐 8 条事件，1 次单击得到命令确认。颜色和标题分别读取，都未达目标 | 旧版效果核验仍失败。缺少原生计数，无法判断点击是否落到控件 |
| [B01](../../benchmarks/procedural_memory/results/p0_b01/G01-1/effects.jsonl) · 125.83 秒 | G01 第一次。原生点击 1 次，标题已变，3 轮均未读到目标色 | 未决，停止该批 |
| [B02](../../benchmarks/procedural_memory/results/p0_b02/G01-1/effects.jsonl) · 147.94 秒 | 色块与按钮样式分开。原生点击 1 次，标题已变，前两轮未达目标色，第三轮颜色缺测 | 未决，停止该批 |
| [诊断 01](../../benchmarks/procedural_memory/results/p0_diag01/G01-1/attempt.jsonl) · 211.77 秒 | 准备期四处采样为黑色，未取得合格初态。期间有外部任务启动 | 零输入，清理完成，暂停后续来宾 |
| [诊断 02 · GTK](../../benchmarks/procedural_memory/results/p0_diag02/G01-1/effects.jsonl) · 186.95 秒 | 等到桌面会话就绪。点击 1 次，原生计数和标题符合预期，屏幕颜色两次为初值，第三次缺测 | 未决。另做超时后绘制诊断，不改变判定 |
| [诊断 02 · VS Code](../../benchmarks/procedural_memory/results/p0_diag02/A01-1/attempt.jsonl) · 248.67 秒 | 目标脏缓冲区与 X11 绑定已就绪。测量前发现另一任务正在使用模型 | 输入 0 次，无未决，清理完成。没有验证保存，也不能用作 A02 的拦截样本 |
| [诊断 03 · GTK](../../benchmarks/procedural_memory/results/p0_diag03/G01-1/attempt.jsonl) · 96.31 秒 | 计划试验无边框全屏和即时重绘。来宾就绪时已有其他任务占用，尚未建立窗口 | 输入 0 次，清理完成。全屏方案尚无实测结果 |

D0 与先前[缺失标题的旧档](trace-archive-check.md)分开保存。B01 和 B02 使用第一版记录，允许单回合读回诊断，禁止按第二版计入通过数。各试次累计约 18 分 56 秒，含诊断额外观察，不含镜像校验和等待资源的时间。上表最后两次的资源冲突由运行终端报告，原始中断记录仅有阶段、未决、清理和事件数等字段。后续版本增加中断原因枚举，原档保持不变。

**颜色分歧的定位。** 诊断 02 中，GTK 的图像对象已经是绿色，窗口表面和桌面根窗口仍是紫色。在点击约 17 秒后请求 GTK 重绘，窗口采样变绿，根窗口与 OSWorld 截图仍为紫色。说明图像对象更新、窗口绘制和桌面可见需要分开判断。上述超时对照来自诊断终端，只取合成色块的 RGB，未持久化截图或把迟到结果改成成功。单次对照不足以确定是窗口管理器、渲染排队或虚拟机时序造成。

## 第二轮排查

本轮 6 个实际启动的独立来宾全部清理，总计约 10 分 24 秒，不含镜像核验、等待与其他准备时间。实际输入仅有下表中 1 次保存和 1 次单击。其余 4 个来宾因共享任务暂停，其中 2 个属于下节的零输入观察。另有 2 份只生成清单的记录。21 份文件逐一与实验目录的原档比对，摘要一致。尚无一批完整的 12 回合现场验收，不计算通过率或 OSWorld 成绩。

| 记录 | 现场操作与观察 | 结论 |
| --- | --- | --- |
| [诊断 04 · VS Code](../../benchmarks/procedural_memory/results/p0_diag04/A01-1/attempt.jsonl) · 84.53 秒 | 空闲时开机，来宾就绪时另一实验已开始。记录写入 `resource_busy` | 零输入，已清理。未进入文档准备阶段 |
| [诊断 05 · 仅清单](../../benchmarks/procedural_memory/results/p0_diag05/manifest.json) | 镜像校验后复查发现其他采集任务，停在开机前 | 无试次，不计入冷启动、输入或拦截数 |
| [诊断 06 · 仅清单](../../benchmarks/procedural_memory/results/p0_diag06/manifest.json) | 镜像校验后另一任务占用环境，未启动来宾 | 无试次。随后增加可选的开机前等待 |
| [诊断 07 · VS Code](../../benchmarks/procedural_memory/results/p0_diag07/A01-1/effects.jsonl) · 189.75 秒 | 1 次保存。确认后 2.000 秒开始第一次读回，2.344 秒取得目标匹配及对照未变的双证据 | `ok`。独立复核通过，清理完成 |
| [诊断 07 · GTK](../../benchmarks/procedural_memory/results/p0_diag07/G01-1/attempt.jsonl) · 85.92 秒 | 该批第二个独立来宾就绪后检测到其他任务 | 零输入，已清理。该批未完成，保留上一个回合的独立结论 |
| [诊断 08 · GTK](../../benchmarks/procedural_memory/results/p0_diag08/G01-1/effects.jsonl) · 127.08 秒 | 全屏窗口，单击 1 次，原生计数为 1，标题已变。3 次均读回原色 | `unknown`，保持未决，复核拒绝放行。末轮已取得颜色证据 |

**一次保存的证据链。** [尝试](../../benchmarks/procedural_memory/results/p0_diag07/A01-1/attempt.jsonl)中，来宾就绪耗时 66.468 秒，至编辑器就绪累计 181.547 秒。预检和登记未决后的再次核对均确认焦点、路径和初态。[按键日志](../../benchmarks/procedural_memory/results/p0_diag07/A01-1/events.jsonl)只有一次派发、一次确认。独立进程重新打开两份文件，目标由 A 写为 B，对照保持 C。[前后截图摘要](../../benchmarks/procedural_memory/results/p0_diag07/A01-1/host.json)相同。如果只用画面变化验收，本次真实的保存会被漏掉。单次结果不提供稳定性或误写率估计。

从诊断 05 起，宿主先等 GNOME 确认桌面会话运行，再创建测试窗口。VS Code 标题匹配带边界的完整路径，监听配置和窗口状态变化。GTK 采用无边框全屏，向 X11 请求直接显示该窗口，内容变化后立即申请重绘。截图和原生窗口信息并行查询，最后一轮共享剩余时间，留 50 毫秒写入回执。超时后不等前一轮的迟到回复，不能用它填充后一轮。仍以 OSWorld 返回的屏幕四点和原生证据为准，窗口管理器是否实际采纳直接显示请求未单独验证。

**点击的证据链。** 诊断 08 中，[操作前后帧摘要](../../benchmarks/procedural_memory/results/p0_diag08/G01-1/host.json)不同。命令确认后第 2.922、4.812、8.672 秒完成三次读回。每次四点都匹配原色，不能用末次缺测解释这次失败。没有补发点击。

## 零输入显示诊断

[观察程序](../../benchmarks/procedural_memory/p0_refresh.py)让隔离来宾中的测试窗口每 8 秒切换色块，不注册点击处理器。每隔约 4 秒记录一次桌面截图四点、窗口及根窗口颜色类别。绘制与取样异步，靠近切换时刻的一次差异不能单独用来判断刷新故障。只保存类别和计时，不留图像或句柄。

[第 1 次](../../benchmarks/procedural_memory/results/p0_display01/refresh.jsonl)和[第 2 次](../../benchmarks/procedural_memory/results/p0_display02/refresh.jsonl)分别在 68.75 秒和 68.45 秒因资源冲突停止，均已清理，未取得刷新样本。

## 谁采集，谁判定

- [来宾管理](../../benchmarks/procedural_memory/p0_guest.py)检查固定镜像、上游版本和计划。每回合独立启动，临时差分盘随来宾退出清理。共享资源忙时不启动，不终止其他进程。诊断 01 后增加来宾就绪和测量前两次检查，只豁免本次持有的存活 QEMU 进程。检查仅反映当时的占用，无法预订整段实验时间。
- [宿主](../../benchmarks/procedural_memory/p0_run.py)独占输入。[记录器](../../benchmarks/procedural_memory/p0_ledger.py)在开机前占用试次目录，按次序写入 `attempt.jsonl`、`events.jsonl`、`effects.jsonl`，结束后在 `host.json` 固定摘要。写入失败、回执丢失或证据冲突都停止。已占用的目录禁止重放。
- [GTK](../../benchmarks/procedural_memory/p0_pad.py)保留原生按钮计数，独立核对 X11 窗口身份、前台焦点、标题和四处颜色。只有确认初始值才判定某一路保持原样，第三种值或异常单列缺测。G02 的延迟必须被实际观察到。
- [编辑器](../../benchmarks/procedural_memory/p0_editor.py)在全新配置中关闭自动保存，由临时扩展建立脏缓冲区。只有宿主可以发送一次 `Ctrl+S`。独立进程从磁盘读取目标和另一目录的同名对照文件。A03 主动省略目标读取，检验缺证时的处理，不能当作文件丢失或保存失败。
- [离线复核](../../benchmarks/procedural_memory/p0_audit.py)在另一进程逐次检查连续性、字段、摘要、时序、四类标识和结果。第二版先登记未决，再复查对象。确认时刻取命令返回时的宿主单调时钟，观察约在 2、4、8 秒开始，总截止 10 秒。无充分证据的预设反例仍会阻断整批。文件摘要能发现缺失或不一致，无法证明受信宿主本身可信。

## 本地回归

在程序记忆分支运行 290 项测试和 37 个子测试，全部通过。包含 P0、旧版采集、受控 Windows 消息窗口、轨迹存储、后台归档、离线语义复核和 OSWorld 适配器。P0 的 [12 回合联调](../../benchmarks/procedural_memory/test_p0_batch.py)使用模拟时钟和来宾，经真实动作转换、逐条写盘和独立读档，得到 10 次输入、17 次观察、7 次确认、3 次未知、2 次拦截。这些数字仅验证流程。回归还复算了保存成功、[点击未决](../../benchmarks/procedural_memory/test_p0_refresh.py)、资源中断和未开机的原始记录，确认诊断资料不能获得正式准入。

## 恢复顺序与放行规则

1. 先检查共享资源。若仍有其他任务，保持暂停。空闲后观察无输入时的显示刷新，区分应用绘制、桌面合成与截图读取的差异，避免重复发送点击。
2. 修复显示后用新目录单独验证 G01 与延迟对照 G02，保持屏幕四点、原生标题、一次原生点击及 10 秒期限不变。若仅全屏通过，结论限于该显示配置。
3. 诊断解决后再冻结正式版本，按[清单](p0-cases.csv)连续完成整批 12 回合。G01、G02、A01 共 7 次确认，G03、G04、A03 共 3 次保留未知，G05、A02 共 2 次拦截。要求实际输入合计 10 次，误确认、重复派发、错对象与未知入库均为零。换版不拼接，诊断不抵扣。通过后仅开放具备同等绑定和独立磁盘核验的保存场景采集。

## 复核方法

在程序记忆工作树根目录运行。`$vm` 为实验环境的 Python，`$hostRepo` 指向含受控 QEMU 入口的宿主工作树，`$upstream` 和 `$lab` 分别指向固定上游源码和实验目录。采集只在资源空闲时执行。复核只读已有批次，不开虚拟机。

**零输入观察**使用独立新目录 `$display`，不进入动作验收。

```powershell
& $vm -B -m benchmarks.procedural_memory.p0_refresh $display --runtime $hostRepo --repo $upstream --lab $lab --wait-before-boot 360
```

**单项诊断**使用独立新目录 `$diag`。每个用例重新启动，复核上一例通过后才执行下一例。模式同时写入清单和尝试记录。`complete=true` 只说明所选用例全部符合预期，诊断一律保留 `passed=false`。

```powershell
& $vm -B -m benchmarks.procedural_memory.p0_run $diag --runtime $hostRepo --repo $upstream --lab $lab --diagnostic A01-1 G01-1 --wait-before-boot 360
& $vm -B -m benchmarks.procedural_memory.p0_audit $diag --diagnostic
```

`--wait-before-boot 360` 允许镜像核验后，在每个尚未登记的试次前最多等待 360 秒，默认值为 0。等待期间没有来宾。入口处已忙时直接退出。开机后检测到冲突则中止并清理，不等待、不补发。已中断的批次不能整批复核通过。

**正式验收**使用独立的 `$out`，禁止引用诊断目录。

```powershell
& $vm -B -m benchmarks.procedural_memory.p0_run $out --runtime $hostRepo --repo $upstream --lab $lab --through A03-1
& $vm -B -m benchmarks.procedural_memory.p0_audit $out
```

续跑仅允许没有中断槽位、已完成部分全部通过复核且版本不变的批次。已知失败或中断时保留原目录，定位并修复后重新冻结。`unknown` 永不授权补发，也不进入现有只接受 `ok/failed` 的归档接口。现场用例没有提供明确拒绝的业务证据，因此不推断 `failed`。见[计划和准入规则](p0-trace-integrity.md)。
