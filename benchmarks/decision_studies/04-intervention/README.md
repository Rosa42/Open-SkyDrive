# 04　动作后果与因果验证

仅限自建进程内模拟器。无需网络、真实输入、模型、外部包或浏览器。项目根 PowerShell，使用本机 CPython 3.13。下列命令会重建本项 .scratch 下的轨迹和计时，交付报告、图解和历史测量不变。已有原始记录时可直接执行测试和 verify.py。

~~~powershell
$b = 'benchmarks/decision_studies/04-intervention'
$s = '.scratch/decision-studies/04-intervention'
$py = '.venv/Scripts/python.exe'
& "$b/scope.ps1" -Snapshot
$env:TEMP = (Resolve-Path $s).Path
$env:TMP = $env:TEMP
$env:TMPDIR = $env:TEMP
$env:OMP_NUM_THREADS = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
& $py -B -S -m unittest discover -s $b -p 'test_*.py' -v
& $py -B -S "$b/collect.py" dev
& $py -B -S "$b/collect.py" all
& $py -B -S "$b/verify.py" --replay
& "$b/scope.ps1"
~~~

- [online.py](online.py) 只有像素、时钟、回执、公开目标序号和是否循环，输出三个候选的假设及一个选择。历史前缀由评估器逐轮沿用指定操作。选择阶段没有世界名、真值、得分和反事实分支。
- [simulator.py](simulator.py) 按完整机制枚举开发、留出和不可识别对，生成固定日志及闭环。动作索引按 −1、0、+1 排列。每轮先冻结选择，后算三分支，实际分支的回执与读回单独交给策略。脚本不接受外部日志或实际操作。
- [grade.py](grade.py) 定义任务净值、归因、失配、恢复、配对成本与实测分位数。[collect.py](collect.py) 在本项暂存目录保存 all.jsonl.gz、all-timing.json、frozen.json 和 summary.json。每行包含一局闭环及固定历史的第四轮，分支真值只供评估器离线复核。
- [diagnostics.py](diagnostics.py) 为事后解释，枚举一至两步的可分性与反转后剩余预算。[verify.py](verify.py) 逐局独立核账、比对原始轨迹摘要、重新生成所有数值表。加 --replay 可从零复算每个动作与三分支。保留原始计时时核对 P50/P95，新跑的墙钟只核样本数，不要求复现旧机器速度。请勿使用 Python -O。
- [scope.ps1](scope.ps1) 比较运行前后 Git 状态和本项文件清单。已脏文件的内容变化及忽略路径无法由状态差分发现。并行会话的新增单列。

[报告](../../../specs/13-adaptive/research/parallel-studies/out/04-intervention/REPORT.md) · [分支图](../../../specs/13-adaptive/research/parallel-studies/out/04-intervention/branches.html) · [结果](../../../specs/13-adaptive/research/parallel-studies/out/04-intervention/result.json)
