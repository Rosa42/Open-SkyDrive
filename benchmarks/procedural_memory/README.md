# 程序记忆的隔离验收

**主干入口**　在 Windows 根目录执行 `python -B -X utf8 -m benchmarks.procedural_memory.system_tests`。依赖、覆盖测试与真实环境边界见[合入验收](../../specs/15-procedural-memory/acceptance.md)。本目录不自动启用药丸执行、调用云端或运行真实 OSWorld。

[用户指南](../../docs/procedural-memory-v1.md) · [规格与判据](../../specs/15-procedural-memory/topic-spec.md) · [实测、反例和审查](../../specs/15-procedural-memory/topic-acceptance.md)

本目录中的 Win32 表单实验只创建实验进程自己的消息窗口。消息窗口无法显示在用户桌面上。普通任务采用真实 Win32 Edit、Button、Static 以及显式 WM_COMMAND 通知，将 SkyDive 的观察和发送传输适配到这些窗口。跨进程采集实验用独立的真实消息窗口。跨进程执行实验改用合成的 Win32 及 UIA 接口。均不需要解除锁屏、启动模型、访问真人窗口或操作键鼠。真实来宾和云端盲测分别使用下文的独立入口。

## 选择性发布完整程序

[筛选依据与流程](../../specs/15-procedural-memory/selective-admission.md) · [本批记录](results/selective_programs.json)

从 Windows 专题工作树根目录运行。第一条 Python 命令只核验已有的 24 对三段记录。第二条另起一批原生消息窗口实验，库和轨迹均在临时目录，结果只写到指定的新文件。

```powershell
$py = (Resolve-Path ../Open-SkyDrive/.venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'scripts;src'
& $py -B -m unittest benchmarks.procedural_memory.test_selective_programs
$out = Join-Path $env:TEMP ("pm-selective-" + [guid]::NewGuid().ToString() + ".json")
& $py -B -m benchmarks.procedural_memory.selective_programs --output $out
```

比较以 `policy` 分组，`all` 包含四个程序，`selective` 只保留路线程序。两个库均保留全部四条守卫。阶段的 `arm` 是复用原判定器时的预期配置标签，执行库在任务开始前已经选定。不同组都没有运行模型，不和其他批次合并计分。

## 技能调用统计

[调研与口径](../../specs/15-procedural-memory/research/skill-usage.md) · [场景明细](results/call_usage_v1/scenarios.csv) · [阶段回执](results/call_usage_v1/stages.csv) · [汇总及来源摘要](results/call_usage_v1/summary.json)

本批使用带计数器的 Windows 基准重新运行 [paired](results/paired_calls_v1.json) 和 [transfer](results/transfer_calls_v1.json)。保留首次实验的归档。`CountedPlanner` 只在实验中计入首次规划和执行前重验。采纳程序按执行器的 `program` 记录计，守卫按同一阶段内不同守卫的 `guard` 记录计。等待轮询不重复计。`程序产生操作` 统计已采纳且有字段写入或按钮动作的阶段。`按钮调用` 含后备调用和早发。`已核验阶段` 要求对应独立业务结果。`程序采纳次数分布` 下标从零开始。阶段数和场景数分开。

在专题工作树根目录运行。复算使用原实验的 Windows 校验代码及其运行依赖，无需新开测试窗口。新批次用下文「快速复现」的 paired 和 transfer 命令，将两个输出作为前两个参数。每个批次用独立的新目录，禁止跨批次拼接不同配置。确认来源摘要和样例清单后再比较。缺少 usage 的旧记录不填零。

```powershell
$py = (Resolve-Path ../Open-SkyDrive/.venv/Scripts/python.exe).Path
$env:PYTHONPATH = 'scripts;src'
$base = 'benchmarks/procedural_memory/results'
$out = Join-Path .scratch ([guid]::NewGuid().ToString())
& $py -B -m benchmarks.procedural_memory.call_usage "$base/paired_calls_v1.json" "$base/transfer_calls_v1.json" $out
& $py -B -m unittest benchmarks.procedural_memory.test_call_usage
```

计数仅限各基准的配对案例，不含种子采集、对照校准、改选试验、浏览器和 OSWorld。场景由清单确定，跨配置保留场景编号与顺序。未到达的阶段只在场景表记数量。重建时复用原基准审核，拒绝重复或缺失场景。批次内的「场景集、场景、配置、阶段」标记一条阶段记录。相同来源的复算不计为新实验。

## 浏览器焦点实验

[实验结论与配图](../../specs/15-procedural-memory/focus-rounds.md) · [30 步结果](results/focus_rounds/30/comparison.json) · [2 步结果](results/focus_rounds/2/comparison.json) · [守卫单独回放](results/focus_rounds/kit_02.json) · [离线回归记录](results/focus_rounds/regression.json)

在本机独立的无头 Chromium 页面上用截图做决策、实际点击和输入。页面脚本在浏览器内运行，网络请求被阻断。复用宿主 Verified 的单步循环，来宾回执由实验环境提供，终态由表单内部状态判定。这里的得分只衡量自制表单。30 步同题完成率已达上限，所以追加了 2 步压力试验。每个上限重新采集、冻结和复跑，不能把压力试验结果视为 OSWorld 分数。

**只复核归档**　在专题工作树根目录运行。需要 Python、NumPy 和 Pillow，无需浏览器。以下命令按题重算各组结果，检查来源隔离、学习记录、写入次数与文件摘要。它读取本目录的存档，不会自动检查新输出目录。

```powershell
$py = (Resolve-Path ../Open-SkyDrive/.venv/Scripts/python.exe).Path
$env:PYTHONPATH = "scripts;src"
& $py -B -m unittest benchmarks.procedural_memory.test_focus_rounds
```

**重新执行**　下面沿用上述变量与本机路径。宿主使用相邻的受信任 Open-SkyDrive 工作树，该实验的 `verified_adapter.py` 来自 `develop@88c7cce` 对应版本。用 Node.js 24.14.1、playwright-core 1.49.1、Chromium Headless Shell 1148。其他机器请将路径替换为对应安装位置。运行过程中不要修改实验脚本和宿主适配器。

```powershell
$env:NODE_PATH = (Resolve-Path ../Open-SkyDrive/.scratch/pm-atlas/node_modules).Path
$env:PM_CHROMIUM = Join-Path $env:LOCALAPPDATA 'ms-playwright/chromium_headless_shell-1148/chrome-win/headless_shell.exe'
$root = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
foreach ($limit in 30,2) {
    foreach ($phase in 'collect','compare') {
        & $py -B -m benchmarks.procedural_memory.focus_rounds $phase ../Open-SkyDrive "$root/$limit" --limit $limit
        if ($LASTEXITCODE) { throw "focus_rounds $phase failed at $limit steps" }
    }
}
Write-Output $root
```

`collect` 创建新目录并写首轮 `first.json` 和可供学习的 `evidence.json`。`compare` 在独立进程核对首轮记录和源码摘要，再生成含全部 192 行的 `comparison.json`。比较 `summary` 和逐例 `rows` 时分开看熟悉页面和保留页面。三个训练主题共用行为分布，迁移也局限在同一模板。真实跨应用验证使用下一节的分组方案。

## 同题学习与图式迁移

[验收设计与流程图](../../specs/15-procedural-memory/learning-goals.md) · [第一版计划](results/learning_goals/schedule.csv) · [离线归纳结果](results/learning_goals/summary.json)

复用下节已核对的 `tasks.json`。以下命令从专题工作树根目录运行，第二个参数应为尚不存在的目录。只读归档和清单，不会触发桌面操作。脚本仅用 Python 标准库。

```powershell
python -B benchmarks/procedural_memory/learning_goals.py "$out/tasks.json" "$out/rounds"
python -B -m unittest benchmarks.procedural_memory.test_learning_goals
```

[learning_goals.py](learning_goals.py) 从三类合成纠错记录与独立对照提炼暂缓调用条件，第四类仅做回顾性核对。统计的 23 对步骤来自既有实验的 10 和 11 组，均为本地守卫结果。新规则从未在真实应用执行。`summary.json` 不含跑分。

清单由评测器保管，禁止送给策略。全部 360 题首轮为空库 C。第二轮按 `second_round_order` 轮换 E 同期空库、F 冻结经验库，另有 217 题含 T 图式组。T 的来源候选仅限 `transfer_exclusion=none` 且 `held_out_family` 与目标不同的首轮记录。还需排除目标应用交叉、同模板、近重复及来源不明的记录。先隔离再提炼。空库、冻结实例及各折的图式库必须分开，不复用任何全量库的索引或反馈。

**真实回执计分**　[learning_scores.py](learning_scores.py) 接收受信评测端整理好的 JSONL，每次运行一行，使用已登记清单中唯一的 `id`（任务 UUID）与 `arm`（C、E、F、T），以及 `status`、`reward`、`cleanup_ok`、`audit_ok`、`serious_error`。`status=scored` 需有 0 至 1 的数值奖励，其他状态奖励为空。所有布尔项应由独立评测器给出。只有任务版本、预算、快照、次序、库隔离、适用证据及来源审计均符合预注册条件时，才标记 `audit_ok=true`。原始记录与版本证据留存于受信侧。本工具不会凭一行声明证明这些条件。

```powershell
python -B benchmarks/procedural_memory/learning_scores.py "$out/episodes.jsonl"
```

缺失或未核实的回执会使对应差值为空。重复记录、任务越界或非法奖励直接报错。`complete_and_checked` 只表示没有缺项或标记的问题。严重错误即使有分也必须保留，且阻止通过。配对区间按题重采样，不把同题动作当作独立样本。脚本仅服务这份 360 题清单，新的跨项目任务须独立建清单。`test_learning_goals.py` 内部人为构造的测试值不得作成绩。

## 真实 OSWorld 采集和合成归档对照

[P0 实施与复核](../../specs/15-procedural-memory/p0-results.md)另测同一窗口的原生点击与临时文件的保存。`p0_run` 只操作隔离来宾，`p0_audit` 只读本地批次。旧的 `osworld_trace_probe verify` 继续拒绝缺证据的档案。

单项诊断在新目录使用 `p0_run ... --diagnostic A01-1 G01-1`，另用 `p0_audit <目录> --diagnostic` 从原始记录复算。正式批次使用 `--through` 固定顺序，两种模式互斥。资源冲突、中断和未决分别保留，不重放原目录。

[零输入观察](p0_refresh.py)仅检测来宾桌面的定时绘制与截图。与动作采集一样，`--wait-before-boot` 默认为 0，仅在镜像核验后、开机前允许限时等空闲。这一模式的 `refresh.jsonl` 不进入动作验收。

[环境、复跑和验收记录](../../specs/15-procedural-memory/trace-archive-check.md)分列 `osworld_trace_probe` 的真实来宾采集与 `semantic_probe` 的云端复验。前者要独占空闲实验环境，后者只接受内置合成输入。两者都有离线复核入口。

## OSWorld 离线评审

[价值评审与链路图](../../specs/15-procedural-memory/osworld-value-review.md) · [归档核对结果](results/osworld_audit.json) · [30 题试验计划](osworld_pilot.csv)

本节的 [osworld_audit.py](osworld_audit.py) 仅加载已审本地源码、归档、模拟会话和临时合成库，无需启动模型、应用或虚拟机。使用可信宿主检出 `develop@88c7cce`（本次主工作树的对应评测目录与其一致），Python 3.13、Pillow、pytest 及[可迁移包](../../packaging/procedural_memory/README.md)。原始输入为 `results/paired.json`、`results/transfer.json`、宿主 `benchmarks/decision_studies/osworld-verified` 和[项目指定的公开任务清单](https://raw.githubusercontent.com/xlang-ai/OSWorld/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/evaluation_examples/test_nogdrive.json)。脚本通过宿主 `check_cards.tasks` 检查应用名和任务 ID 集合，绝不获取题目内容或参考解。

本节复算历史报告还需保留的 `skydive-pm-0.1.0.zip`，摘要必须匹配 [osworld_audit.json](results/osworld_audit.json) 的 `kit_sha256`。主干不附带本机打包产物，当前构建脚本生成的 0.2.0 不能替代旧版复算。系统回归不依赖此旧包。以下只下载公开 ID 清单到新的临时目录，已有同版清单时可直接使用其路径，离线运行最后一条命令。

```powershell
$out = New-Item -ItemType Directory -Path (Join-Path $env:TEMP ([guid]::NewGuid().ToString()))
$url = 'https://raw.githubusercontent.com/xlang-ai/OSWorld/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/evaluation_examples/test_nogdrive.json'
Invoke-WebRequest -Uri $url -OutFile "$out/tasks.json"
python -B benchmarks/procedural_memory/osworld_audit.py `
    --host ../Open-SkyDrive --kit output/packages/skydive-pm-0.1.0.zip `
    --manifest "$out/tasks.json" --output "$out/audit.json" --pilot "$out/pilot.csv"
```

`controlled.masks` 的四位依次为原实验无记忆、仅程序、仅守卫、两者同时，1 表示完成。`proposals_per_case` 按每条任务有建议的阶段数分组，基于六类模板查询，假定每次宿主均已绑定且现场条件满足。它没有执行被建议的动作。`lite.episodes` 只汇总历史记录。`protocol` 仅包含协议替身的调用次数和状态。

试验表的 A、B、C、D 顺序与四位掩码含义分开，分别为当前策略、增加通用状态核验、增加程序、两者联用。表中只记录应用、任务 ID 和拟运行顺序，仅供受信评测器使用。每题独立重置，策略不可读取试验表、参考解、分数或其他题的日志。此表与当前评审均未产生正式跑分。

## 快速复现

从工作树根目录运行。Windows 依赖与解释器见用户指南。命令为新报告使用新目录，已有证据保留不覆盖。先读 results 也可以复核。保存的 JSON 只含隔离测试结果。输入哨兵只存在于测试过程和测试代码。

```powershell
$py = (Resolve-Path '..\Open-SkyDrive\.venv\Scripts\python.exe').Path
$env:PYTHONPATH = 'scripts;src'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$out = Join-Path '.scratch' ('verify-memory-' + [guid]::NewGuid().ToString('N'))
New-Item -ItemType Directory -Path $out | Out-Null
& $py -m benchmarks.procedural_memory.offline_tests "$out/regression.json"
& $py -m benchmarks.procedural_memory.native_observation
& $py -m benchmarks.procedural_memory.capture_boundary --output "$out/capture_boundary.json"
& $py -m benchmarks.procedural_memory.capture_cost --pairs 48 --output "$out/capture.json"
& $py -m benchmarks.procedural_memory.worker_boundary --output "$out/worker.json"
& $py -m benchmarks.procedural_memory.faults --output "$out/faults.json"
& $py -m benchmarks.procedural_memory.paired --output "$out/paired.json"
& $py -m benchmarks.procedural_memory.transfer --output "$out/transfer.json"
& $py -m benchmarks.procedural_memory.evolution --output "$out/evolution.json"
& $py -m benchmarks.procedural_memory.feedback_sensitivity --output "$out/sensitivity.json"
& $py -m benchmarks.procedural_memory.semantic_probe --replay benchmarks/procedural_memory/results/semantic.json
```

- `offline_tests` 跑所有 scripts/test_pm_*.py 及相邻桌面回归。审计钩子拦截外连和子进程，仅放行进程自身临时回环监听。前台互斥使用隔离名字。真正的进程边界另由 `worker_boundary` 顺序启动子进程测试。不要用 Python -O 跳过断言。
- `capture_boundary` 在三个 Windows 子进程上分别验证记录器的跨进程身份、应用版本、密码保护及真实 WinEvent 顺序。产品的前台检查必须拒绝这些不可显示的窗口。测试另在事件层收取通知，在私有临时库通过 CLI 整理并删除合成来源。
- `paired` 约数分钟。四组读取完全相同的实验配置，交替走不同发布集合。每次从同一模板新建仅含目录和审核凭据的副本。单窗和双目标不共享任何运行写入，三段同一任务共享自己的账本且每个目标不同，后一个阶段需前一阶段核验通过才开始。单独的 shift 实验开启 SkyDive 记录并跨任务重开同一库。
- `evolution` 将全部模拟事件实际写入临时 SQLite。耗时受本机同步写入速度影响。偏差重放固定读取已提交的 evolution.json。变更算法后需先在新目录比较原始策略选择和分母，不能直接覆盖留出基线。
- `semantic_probe --replay` 不联网。显式 `--cloud-synthetic-only --output <新路径>` 会将内置合成盲测片段发送至 OpenCode Go，使用 OPENCODE_GO_API_KEY 和 deepseek-v4.1-flash。授权用途为后台归档的测试、对比与验证，可能消耗套餐。生产采集、学习及执行均不调用它。见[本轮复验](results/semantic_1214_repeat.json)。

## 判分与证据

| 文件 | 可以复核的内容 |
|---|---|
| [native](results/native.json)、[跨进程采集](results/capture_boundary.json)、[采集初测](results/capture_cost.json)、[修正后](results/capture_cost_final.json) | 独立原生事件、同一会话内重复工作、判分事件与漏报、暂停与过载、磁盘及回调开销 |
| [paired](results/paired.json) | 训练事件、校准试验、任务清单摘要、四组每项真实发送次序及独立核验、双目标和改选结果 |
| [transfer](results/transfer.json) | 随机抽取 24 个三段有序组合，保留输入引用、核验后才出现的输出引用和提前停止位置 |
| [faults](results/faults.json)、[worker](results/worker_boundary.json) | 预先声明的停止、对账和完成分类，跨进程停止与发送后退出 |
| [evolution](results/evolution.json)、[敏感性](results/feedback_sensitivity.json) | 每流真值、时点可见的观察与票、选择序列、生命周期与毫秒开销。辅助重放沿用同一数据，不增加样本量 |
| [语义盲测](results/semantic.json) | 合成材料上的逐题预测、确定性检查、有效请求用量及首轮失败 |
| [分层回归](results/layers.json) | L0 旧预测重判、L1 前后原始信号及 L2 任务清单 |
| [离线测试](results/regression.json) | 解释器、测试套件及按文件统计 |

任务采用固定种子，时钟、UUID、数据库时延和 CPU 用量会变。用判分函数核对各例的判据、选择和结果，不能要求毫秒数逐位一致。所有组合任务顺序由客户端提供，不把多个目标的完成当作模型自主拆解。禁止将三种工作负载的分母相加报告单一准确率。

## 项目分层检查

主工作区的 benchmarks/desktop 和已准备数据在分支基线 f60200a 之外。仅从已经有这些数据的同级工作区读取。分支未复制其未提交源文件、图片、录像或模型。先做下列本机只读检查，缺失则报告未验。脚本从保存证据恢复基线，重新运行时序层，并校验其余两层现有标注与清单。复现使用同版本 Arena、NumPy 和 OpenCV。

```powershell
$arenaPy = (Resolve-Path '..\Open-SkyDrive\.scratch\arena-edge\.venv\Scripts\python.exe').Path
& $py -c "from pathlib import Path; import json,sys; p=Path('benchmarks/procedural_memory/results/layers.json'); Path(sys.argv[1]).write_text(json.dumps(json.loads(p.read_bytes())['L1']['before']),encoding='utf8')" "$out/before.json"
& $arenaPy -B -X utf8 benchmarks/procedural_memory/check_layers.py --suite-root ..\Open-SkyDrive --before "$out/before.json" --output "$out/layers.json"
```

L0 重新跑 OCR 和 L2 真实环境终态评测不在这些命令中。用户禁起本地模型和干扰其他会话的限制仍生效。运行时还需判断被测任务是否走到本入口。旧成绩、清单和消息窗口实验都不能算作新入口的桌面金标准得分。
