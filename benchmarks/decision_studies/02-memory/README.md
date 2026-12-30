# 02　中断后的事实记忆

[报告](../../../specs/13-adaptive/research/parallel-studies/out/02-memory/REPORT.md) · [时间线与逐次明细](../../../specs/13-adaptive/research/parallel-studies/out/02-memory/timeline.html) · [机器结果](../../../specs/13-adaptive/research/parallel-studies/out/02-memory/result.json)

从仓库根目录运行。只用 Python 标准库。首次测量为 64 位 Windows、CPython 3.12.13，内存按本机 Python 对象大小统计，逐字节复核请使用同样版本和文件行尾。无需模型、网络、桌面或其他评测器。

```powershell
$code = 'benchmarks/decision_studies/02-memory'
$work = '.scratch/decision-studies/02-memory'
New-Item -ItemType Directory -Force -Path $work | Out-Null
$env:TEMP = $env:TMP = $env:TMPDIR = [IO.Path]::GetFullPath($work)
$env:PYTHONUTF8 = '1'
$env:PYTHONHASHSEED = '0'
python -B "$code/test_memory.py" -v
python -B "$code/verify.py" --rebuild
```

上述两条 Python 命令不覆盖已发表的结果。`--rebuild` 直接从冻结的生成器重建每个包及候选，独立核对事件时序、双读、回执、标签、内存、余量和分母。若有首次的 `raw.json`，还会比较整份记录。首次本机工作区另可运行 `python -B "$code/verify.py"`，从原始记录逐条复算，检查冻结文件的哈希。实测耗时会随负载变化，只核对计时样本量。

## 首次运行记录

以下为留出前后生成本次成果的顺序。仅需复核时用上面的命令。重新测时请在空白实验副本中进行，保留原始结果。`freeze` 拒绝重写已有登记，`run` 会写本次目录内的结果和本地原始记录。

```powershell
git -c core.quotePath=false status --porcelain=v1 -uall | Set-Content "$work/before.txt" -Encoding UTF8
python -B "$code/study.py" freeze
python -B "$code/study.py" run
python -B "$code/render.py"
python -B "$code/verify.py"
```

- `memory.py` 的 Engine 每次只消费一个已到达批次。输入为公开的会话与代际、原截止、有限语法指令、语音起点与修订、可见的版本表和对象读数、模拟决定回调及已发回执。choose 只看新目标、对照表和当前读数，没有环境句柄。没有任何输入设备或实际执行函数。
- `scenes.py` 隔离构造器与公开读数转换。Case、场景名、切分、目标答案、种子、将来事件只属于评估器。同一时刻不在批内发布。每个任务有单一在途操作，回执可迟到。
- `test_memory.py` 只含开发用练习表单。`study.py` 冻结、回放、计分、单线程计时。`verify.py` 不调用原计分器，另从原始列表和布尔矩阵核对正确请求。`render.py` 用结果数据生成独立 HTML，时间线说明对应本次固定交还对。
- `.scratch/decision-studies/02-memory/` 下的 `preregistered.md`、`freeze.json`、`raw.json`、`red_*.txt`、`test_pass.txt` 和 `verified.txt` 分别保留登记、文件版本、原始事件、开发期失败与复核证据。没有读取历史逐帧数据。
