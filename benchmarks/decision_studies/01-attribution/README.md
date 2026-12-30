# 01 主体与状态变化 · 单线程复现

从项目根运行。只用现有 Python、NumPy、OpenCV，重绘图另需 Pillow 和 Windows 微软雅黑。[留出前约定](PLAN.md)与 [冻结摘要](frozen.json)配套。[报告](../../../specs/13-adaptive/research/parallel-studies/out/01-attribution/REPORT.md)说明结果。

~~~powershell
$b = 'benchmarks/decision_studies/01-attribution'
$work = '.scratch/decision-studies/01-attribution'
New-Item -ItemType Directory -Path $work -Force | Out-Null
$env:TEMP = (Resolve-Path $work).Path
$env:TMP = $env:TEMP
$env:PYTHONIOENCODING = 'utf-8'
$env:PYTHONDONTWRITEBYTECODE = '1'
$env:OPENBLAS_NUM_THREADS = '1'
$env:MKL_NUM_THREADS = '1'
$env:OMP_NUM_THREADS = '1'
$env:OPENCV_OPENCL_RUNTIME = 'disabled'
$env:PYTHONPATH = "$PWD\.venv\Lib\site-packages;$PWD\packaging\ppocr\.venv\Lib\site-packages"
$py = "$PWD\.venv\Scripts\python.exe"
& $py -B -m unittest discover -s $b -v
~~~

已有本机 JSONL 时直接复核。第一条从原始框和耗时复算，第二条还会逐帧重做推理。范围核查在本机有 `before.json` 时同时核对初始 Git 状态和十个输入文件。其他并行课题只计路径变动。

~~~powershell
& $py -B "$b/verify.py"
& $py -B "$b/verify.py" --replay
& $py -B "$b/scope.py"
~~~

从空的本项临时目录重建时，先运行下面两条生成 3 份本地逐事件记录，再运行上面的复核。重跑会更新本项临时目录中的同名计时文件。已发布的 `result.json` 保留首次计时。新运行只比决策和计数，若因负载改变了超时，计数验证也会失败。

~~~powershell
& $py -B "$b/run.py" dev
& $py -B "$b/run.py" holdout
~~~

可选的 `& $py -B "$b/diagram.py"` 从列表证据重绘 PNG。初次研究在开发后用 `run.py freeze` 写入冻结摘要，再跑留出。已有摘要时启动前验证内容，不更新摘要。初次汇总用 `verify.py --build`，依赖本次的初始工作区与 CPU 采样记录，普通复现无需执行。

## 记录边界

- `scenes.py` 生成画面和评估器私有标注。`observer.py` 只处理当前灰度阵列、两种时间和初始公开指令。`BoxDiagnostic` 单独接收当前可见主体框。无网络、模型、真实输入或游戏接口。
- `study.py` 计时并在观察后评分。`run.py` 写本项 `.scratch` 下的 `field.jsonl`、`vertical.jsonl`、`lists.jsonl`。每行一个机会，`truth` 有六个采集时刻，`groups.<mode>.rows` 只有五个到达时刻。框为半开 XYXY。读回帧不得送回推理。
- `verify.py` 检查顺序、可见历史配对、初始序号、方向、每帧框归属、互斥结果及分位数。冻结文件按 UTF-8、LF 核对。测试只用开发布局。未安装依赖时不要联网下载。
