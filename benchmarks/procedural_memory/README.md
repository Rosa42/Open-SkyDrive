# 程序记忆的隔离验收

[用户指南](../../docs/procedural-memory-v1.md) · [规格与判据](../../specs/15-procedural-memory/topic-spec.md) · [实测、反例和审查](../../specs/15-procedural-memory/topic-acceptance.md)

本目录中的 Windows 实验只创建实验进程自己的消息窗口。消息窗口无法显示在用户桌面上。普通任务采用真实 Win32 Edit、Button、Static 以及显式 WM_COMMAND 通知，将 SkyDive 的观察和发送传输适配到这些窗口。跨进程采集实验用独立的真实消息窗口。跨进程执行实验改用合成的 Win32 及 UIA 接口。均不需要解除锁屏、启动模型、访问真人窗口或操作键鼠。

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
- `semantic_probe --replay` 不联网。显式 `--cloud-synthetic-only --output <新路径>` 会将脚本内置的合成盲测片段发送至 OpenCode Go，使用 OPENCODE_GO_API_KEY 和 deepseek-v4.1-flash。仅在另行授权调用时使用，可能消耗套餐。生产采集、学习及执行均不调用它。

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
