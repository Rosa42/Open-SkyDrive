# 03-value · 在哪一帧复查

仅用 Python 3.12 标准库。工作区根目录下启动一个 PowerShell，临时目录和运行记录限于本项。实测数据见[报告](../../../specs/13-adaptive/research/parallel-studies/out/03-value/REPORT.md)和[图解](../../../specs/13-adaptive/research/parallel-studies/out/03-value/timeline.html)。

## 最小复验

```powershell
$b = "benchmarks/decision_studies/03-value"
$s = ".scratch/decision-studies/03-value"
New-Item -ItemType Directory -Force "$s/tmp" | Out-Null
$env:TEMP = $env:TMP = (Resolve-Path "$s/tmp").Path
$env:PYTHONUTF8 = "1"
python -B "$b/test_value.py" -v
python -B "$b/verify.py"
```

验证器从两次冻结的场景重算全部策略，用另一种像素读取和计分方法检查决定、分母、配对差与区间。无需历史 trace。若本地已有原始测量，还会比对逐局记录。原工作区可加 `--local --scope` 检查当次计时、输入哈希及工作区基线。后两项依赖初始现场，换机器请用默认命令。冻结脚本校验文件字节，拷贝时保留原换行。

## 全部重测

沿用上方变量。下列命令将替换本项 scratch 内的运行记录，计时会变，已交付的报告和 JSON 保持不动。

```powershell
python -B "$b/develop.py"
python -B "$b/study.py" --lock
python -B "$b/study.py" --measure
python -B "$b/challenge.py" --lock
python -B "$b/challenge.py" --measure
python -B "$b/cost_probe.py"
python -B "$b/verify.py"
```

- [初次判据](PREREG.md)和[初次冻结](frozen.json)保存开发网格结果。读过第一轮后扩展廉价对照，首轮归入开发。[第二次判据](CHALLENGE.md)和[第二次冻结](challenge-lock.json)标明新切分。已有锁只核对，不覆盖。
- [value.py](value.py)处理交付和调度。[scenes.py](scenes.py)独占首轮生成、毫秒真值和评分。[challenge.py](challenge.py)在进程内临时替换同一测试器的生成器和调度函数，沿用其余流程。每个策略单独初始化。
- [study.py](study.py)采集分块 CPU、逐局墙钟和逐局判断，另跑全查上限。首轮文件在上述 scratch 根目录，第二轮在其 challenge 子目录。可分别执行两脚本的 `--replay` 重放。独立的 [cost_probe.py](cost_probe.py) 只做计时诊断。
- [publish.py](publish.py)用于从当前测量生成公开 JSON，执行会更新本项 result.json，最小复验和全量重测均无需执行。无外部包、模型或真实输入。
