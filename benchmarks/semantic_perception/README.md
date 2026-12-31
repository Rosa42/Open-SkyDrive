# 端侧连续感知与交互评测

第一阶段按同一份运行清单中 13 项有效官方结算验收。[合入验收目标](../../specs/13-adaptive/research/stage-one-integration.md)为 6,300 分，原进阶目标为 6,500 分，均分 500。[develop 整轮结果](../decision_studies/system-integration/FULL24.md)为 6,587 分。缺项、超时、导出失败和不同运行中的最好成绩都不能拼成一个完整结果。同版多轮稳定性按[原计划](../../specs/13-adaptive/research/semantic-perception-plan.md)另报。

## 从输入到执行

[第二版开发记录](NEXT.md)列出新增的通用操作、证据要求、失败条件和验证顺序。[实测记录](RESULTS.md)仅报告已核验的结果。[四个零分项的诊断](ZERO-SCORE-ANALYSIS.md)区分实测阻塞点与待验证原因。[双路方案](../../specs/13-adaptive/research/decision-and-prediction.md)给出设计。[预测实验和在线核验](PREDICTION.md)记录接入隔离评测的只读观察器和运行证据，默认桌面控制器不变。

1. [场地](arena_host.py)用隔离的离线 Chromium 打开英文连续模式。选题、启动和导出属于评测器。候选生成器看不到题号、标题、操作场地的浏览器对象、正式得分导出和人工框。传入的是删去标题行的公开说明、遮住控制栏的画面和浏览器进程树实际播放的声音。场地校验使用的固定坐标、界面指纹和颜色仅在场地侧。策略没有接入竞技场专用解题脚本。代码按接口分层，尚未使用系统沙箱将策略进程与评测进程分开。
2. [SemanticStream](../../src/freefall/perception/semantic.py)在全屏上发现区域，更新身份和速度，结合三帧变化及空间关系。慢速识别结果必须通过当前画面复核。文字在容器内移动时，[MovingText](../../src/freefall/perception/moving_text.py)按历史框投影并检查局部外观。断流、漏帧和身份歧义会废弃相关绑定。
3. [进程音频](arena_audio.py)在本机转写。声音起点、识别完成时刻和转写修订分开记录。[有序视觉历史](../../src/freefall/perception/episodes.py)保留同一位置连续出现的不同内容。相对时间引用以起声画面为锚，按最终要求查找对应历史，再匹配到当前画面中的缩放候选。
4. [本机 Qwen3.8-4B](local_planner.py)解析说明、语言指代和候选 ID。只有指向项目 GGUF 及指定别名的本机服务才会接收请求。[SonicDecision Pro](../../src/freefall/decide/sonic.py)在 CPU 上使用文本嵌入和决策头，从已提出的候选中选择。日志保留真实路由、分数和需要复核的决定。Pro 这里没有直接接收视频，语义证据由感知及语言模块提供。无有效候选时可以直接等待。
5. [控制器](agent.py)将选择绑定到当前可见对象。相同语义选项允许复用决定，每次实际操作前复核画面。只有宿主确实发送输入，才会提交已执行历史、视觉循环和跟随状态。局部画面变化只证明出现变化。是否成功由独立的官方报告判断。

这是 Open-SkyDrive 的可选评测入口。默认桌面控制器没有接管、全局热键或全系统音频采集。当前实验没有调用云端模型。

## 多轮稳定性

事先选定同一冻结版本，按启动先后顺序保留每个运行目录，包括失败的运行。首次达到目标后，以该次为起点至少完成三次全套。使用下面的命令，将三个路径换成实际目录。

~~~powershell
& .venv/Scripts/python.exe -B benchmarks/semantic_perception/stability.py RUN_1 RUN_2 RUN_3
~~~

[核验工具](stability.py)逐次运行 [audit.py](audit.py) 的核验逻辑。要求 13 项齐全、同一版本的动作审计（v4 或 v5）、运行标识互异、后一轮在前一轮结算后启动。除运行标识、时间和压缩包整体摘要外，清单字段全部相同，包括任务顺序、逐文件源代码摘要、场地、模型文件、依赖、渲染请求和采样选项。每个压缩包仍单独核验。发现异常时保留运行记录，不给出合并统计。退出码 0 仅表示可以比较。每轮原分见 `runs`，达标次数见 `reached`，另报最差总分、平均总分和总分的总体标准差。三次都达标也只代表所测三次。工具不能识别未提供的运行目录，不能证明不同机器的硬件、驻留服务权重或本地负载相同。

## 本机复现

当前 Windows 环境具备项目 Python、llama.cpp、Qwen GGUF、SonicDecision Pro ONNX、PP-OCRv5、Sherpa ONNX 和 Playwright 资源。以下路径是本机工作目录，临时目录内容不随仓库分发。若来源缺失，先恢复相应本地资源。运行器不自动下载模型。详细输入隔离和运行限制见[场地说明](NOTES-arena-host.md)及[音频说明](NOTES-audio.md)。

~~~powershell
$py = Join-Path $PWD ".venv\Scripts\python.exe"
$bench = Join-Path $PWD "benchmarks\semantic_perception"
$assets = Join-Path $env:TEMP "sky-sonic-pro-probe"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONPATH = "$env:TEMP\sky-arena-study-1229\deps;$bench;$PWD\src;$PWD\scripts;$assets\extra;$env:TEMP\sky-sonic-lab\pydeps;$PWD\.venv\Lib\site-packages;$PWD\packaging\ppocr\.venv\Lib\site-packages;$PWD\.scratch\arena-edge\.venv\Lib\site-packages;$PWD\packaging\ppocr"
$env:FREEFALL_SONIC_DIR = Join-Path $PWD ".scratch\latent-object-probe\perf"
$env:FREEFALL_SONIC_TOKENIZER = Join-Path $assets "WorldSeek-Embedding-Mini-ONNX\tokenizer.json.xz"
$chrome = Join-Path $env:LOCALAPPDATA "ms-playwright\chromium_headless_shell-1228\chrome-headless-shell-win64\chrome-headless-shell.exe"
& $py -B "$bench\stage.py"
& $py -B scripts/local_llama.py
$run = Join-Path $PWD ".scratch\semantic-perception\run-$([guid]::NewGuid())"
& $py -B "$bench\run_local.py" --output $run --chrome $chrome --seconds 900 --render d3d11
& $py -B "$bench\audit.py" $run
~~~

上述命令沿用第二次全套运行的浏览器渲染请求。复现第一版环境时省略 `--render d3d11`，使用该次归档的源码和启动参数。具体运行清单见[实测记录](RESULTS.md)。已有完整本机场地时可直接执行 stage.py 校验，首次准备请用 `stage.py --help` 查看从已有本地副本导入的选项。

默认顺序为场地目录顺序。可用 --tasks 显式指定一次性任务顺序。--seconds 表示单项墙钟上限。--snapshots 配合 --interval 才会保存采样画面，正式结算截图单独保留。--silent 仅供无声诊断。--florence 指向已下载的固定模型目录，启用异步整图区域描述。验证默认配置时关闭此选项。脚本运行期间保持系统音量，部分设备可以听到浏览器音频。

输出目录包含清单、源码压缩包和逐项目录。每个逐项目录下的 trace.jsonl 包含公开说明、语音文本、OCR、推理、拒绝和回执。请将这些数据保存在本机。核验只使用同一份清单中的原始数据。主进程异常退出且没有 attempt.json 的任务视为未完成。audit.py 验证文件摘要、运行标识、选场记录、导出语言和模式、回合计分与时序。未知正式导出 ID 只能按已核准的选场、单项一致性和跨项不重复核验。摘要用于防止误混淆，无法防止有人重写全部证据。

### 新版决策和模型证据

带有 `action_trace_version` 的清单还记录[模型来源](provenance.py)和[逐动作核验](action_trace.py)。SonicDecision 直接校验交给加载器的字节。Qwen 记录 GGUF 和服务端程序的磁盘摘要，请求前另查本机监听进程、参数和别名。该方式无法证明常驻服务的内存权重与当前磁盘完全一致。OCR 和语音也记录磁盘摘要。依赖版本来自本机包元数据。

版本 2 要求持续按下必须有对应的释放。移动被拒绝或运行结束时尚未释放的，由宿主对先前确实按下的指针执行一次安全释放并记录相同决策编号。版本 1 仍可核验已记录的动作，末尾未显式释放时报告 `missing_release`。版本 1 在拒绝后没有单独记录安全释放。

版本 3 保留释放检查，另把具名关联选择绑定到画面连续片段、学习版本、记忆修订和语音修订。重新学习后即使文字相同也要重新请求 Pro。全部可见选项都要有稳定的唯一名称和可用位置。控制器与输入宿主在发送前复查当前关联和目标。离线核验对照学习、修改和中断记录，检查所用决策的版本、点击位置及是否已答。仅比较当前图标的通用条件许可与具名关联分开。旧清单按自身版本复核，不能补证当时没有记录的条件。

版本 4 继续核验上述条件。分配操作的 Pro 选择增加语音修订号和部分分配标志。候选、决策及发送前的语音和画面版本必须一致。只有完整方案可申请提交。运行清单记录截图采样间隔。脱敏快照逐张写入，结算前确认最后一次写入。若要按 full-07 同样的顺序保留逐帧证据，将运行参数加上 `--tasks A1 A2 E3 C1 B1 B3 C2 D1 E2 D2 B2 E1 E4 --snapshots --interval 1`，且使用新的输出目录。

版本 5 将颜色对比的点击决定绑定到当时的语音修订与连续观测。视觉对应组或语音状态中断时，撤销未执行的批准。日志对照撤销序号、画面代际和语音修订，独立检查点击权限。已发出的操作另查可见颜色变化，反馈不能批准下一步。[模型](../../src/freefall/decide/sonic.py)仅在单项内复用最多 16 批完全相同的文本编码向量，每次调用均重新执行决策头。可比较运行的源文件、模型与环境要求保持不变。

每个提议保留选择编号、适用条件摘要、当前帧、连续片段编号、语音修订、指令摘要和有效期。回执按提议编号逐一核对。动作开始时间必须在有效期内，安全释放允许跨越失效边界。对耗时较长的拖动，开始时有效仍可能在结束时失去目标。审计分列条件预授权、其他选择首次执行、再次执行、持续移动和释放。首次执行也可能只是从一个动作和等待之间选择。程序给出的目标和轨迹不计作模型自主定位，日志完备也无法证明每条感知证据在语义上都正确。早期运行只核对当时可用的证据，不能事后补写选择记录。

## 离线诊断

- [独立标注](NOTES-annotations.md)和 [score.py](score.py)仅用于回放评分，策略不读取。原有少量画面用于开发，不可作为未见任务泛化证明。
- [replay.py](replay.py)可对已有连续 JPEG 及到达时间回放，--sonic 只测观察选项。它不产生游戏分数。
- 使用 python -B -m pytest -o addopts= -q -p no:cacheprovider benchmarks/semantic_perception 验证局部功能。随机器资源不同，同机推理延迟会明显变化。
