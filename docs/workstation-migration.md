# Windows 工作机迁移提示词

可将下方「给工作机 Codex 的任务」整段交给工作机上的 Codex。目标是恢复公开代码和运行能力。个人技能、会话、截图、操作轨迹和令牌不在仓库中。

## 给工作机 Codex 的任务

请在当前 Windows x64 工作机实际安装并验收 Open-SkyDrive 的 develop 开发版。先确认公司软件、外网与数据使用政策，只使用允许的源和用户级目录。不上传公司数据，不开启云端操作、免确认、开机自启或后台录音。请实际运行下列步骤，逐个排查失败，不要只输出安装建议。

### 1. 准备源码

确认 Git、磁盘空间、带 Tk 的 x64 Python 3.13、OCR 用 Python 3.12 和 Vulkan 设备。当前版本的 llama.cpp 启动参数使用 Vulkan0，未验证纯 CPU 配置。推荐预留 10 GB 以上用于安装、缓存与解压。缺少环境时优先使用允许的用户级安装方式或已安装的 uv。不要修改系统默认 Python 或关闭安全策略。

在我指定的工作目录下操作，未指定时使用当前用户的开发目录。首次获取用以下命令。已有仓库先确认 origin 地址、当前分支和工作区，用 fetch 和快进同步，保留本地改动。遇到冲突另建干净目录。记录实际路径和提交号，阅读 AGENTS.md、README.md、本文与 specs/README.md。

~~~powershell
git clone --branch develop https://github.com/Rosa42/Open-SkyDrive.git
Set-Location -LiteralPath .\Open-SkyDrive
git rev-parse HEAD
git status -sb
~~~

### 2. 安装主环境与模型

使用 PowerShell 逐条执行并核对退出码。现有虚拟环境先检查版本和解释器，不要覆盖或跨机器复制。以下环境变量只用于当前会话。优先用 py，缺少 Windows 启动器时可用对应的实际解释器路径。若是没有内置 pip 的 uv 环境，改用 `uv pip install --python $py` 和 `uv pip check --python $py`，OCR 同理改用 $ocr。不要随意替换固定版本。

~~~powershell
$env:PYTHONUTF8 = "1"
py -3.13 -m venv .venv
$py = (Resolve-Path -LiteralPath .\.venv\Scripts\python.exe).Path
& $py -m pip install -e ".[voice,observation,research,dev]" sherpa-onnx==2.0.4
& $py -m pip check
& $py -c "import tkinter, win32gui, comtypes, sounddevice, sherpa_onnx, onnxruntime, xlsxwriter"
& $py scripts\workstation_assets.py --install
& $py scripts\workstation_assets.py
~~~

[资源清单](../packaging/windows-assets.json)固定了 llama.cpp b13729 Vulkan、Qwen3.8-4B Distill Q4_K_M 和 Sherpa ONNX 中英流式语音包的来源和校验值。只下载缺失资源，已有文件不同则保留并报告。可通过 `--only models`、`--only llama-cpp` 或 `--only speech` 分开安装。若网络受限，可将清单中三个原始资源按 URL 的原文件名存入获准离线目录，使用 `--install --cache <目录>`。不得跳过摘要验证。检查 127.0.0.1 的 18084 端口，遇到已有其他服务时保留对方进程。程序首次启动自行创建本机凭据。

### 3. 独立安装 PP-OCRv5

OCR 使用独立虚拟环境，避免与主环境的 ONNX Runtime 冲突。保留仓库中 ocr.py 的 LF 换行。使用 -I 隔离可能继承的 Python 路径。下载脚本校验检测模型、识别模型及字典，仓库不附权重。

~~~powershell
py -3.12 -I -m venv .\packaging\ppocr\.venv
$ocr = (Resolve-Path -LiteralPath .\packaging\ppocr\.venv\Scripts\python.exe).Path
& $ocr -I -m pip install -r packaging\ppocr\requirements.txt
& $ocr -I -m pip check
& $ocr -I packaging\ppocr\download.py
& $ocr -I -c "import runpy; runpy.run_path('packaging/ppocr/ocr.py')['ScreenOCR'](backend='cpu'); print('OCR OK')"
~~~

### 4. 本机验收

先跑离线回归、图标识别模型和语音加载检查。麦克风不用录音。再启动本地推理，使用临时技能检查常识参与 4B 规划。下面的终端命令不应打印任何密钥。

~~~powershell
$env:PYTHONPATH = "$PWD\scripts;$PWD\src"
& $py scripts\check_long_tasks.py --full
& $py -c "from screen_control.knowledge import load,DATA; from screen_control.worker import ocr_paths; from observer.vision import Model; from pill_voice import recognizer; print('rules',len(load(DATA))); print(ocr_paths()[1]); Model(); recognizer(); print('vision and voice OK')"
& $py scripts\local_llama.py
& $py scripts\smoke_app_knowledge.py --planner
~~~

仅在当前交互桌面空闲、允许控制测试窗口时逐项执行以下命令，执行期间不要切换焦点。使用合成数据与临时窗口，禁止操作已有工作文档、外发或提交。无交互桌面时单列未验证项。

~~~powershell
& $py scripts\smoke_app_knowledge.py --isolated
& $py scripts\smoke_desktop_loop.py --pill
& $py scripts\smoke_composition_planner.py --development
& $py scripts\smoke_dynamic.py --isolated
& $py scripts\smoke_parallel.py --isolated
& $py scripts\smoke_recipes.py --isolated
~~~

以上隔离测试使用合成材料和临时窗口，执行期间保持桌面空闲。用模拟远端检查并行路径。不要在工作机上运行真实云端测试或发起工单创建。只需匿名下载公开 develop 分支，不需要个人 GitHub 账号。

启动 Freefall-Pill.cmd，确认屏幕顶部药丸可见，重复启动能唤出同一窗口。选择「本机 Qwen 4B」，用「组合 写一首关于西湖的诗，只预览」验收本机生成。仅在临时窗口测试「看屏 → 常识」。遵守仓库的操作确认和读回规则。服务默认按需启动，不要把上游安装包当成本开发版。

### 5. 移交

不要从旧电脑复制 .venv、.python、server.key、.env、日志、用户目录、Skills 数据库、轨迹或令牌。不要打印 OPENCODE_API_KEY。只报告工作机是否已在获准环境中配置该变量，未授权时不要调用云端，不要发送截图。代码中有端云协同、调研和 Excel 能力，云端联调需要单独的网络和凭据条件。本次不发布代码或上传文件。

最终请给出本地路径、分支和提交、启动入口、已实测功能、失败与跳过项、下一步处理方法。分别说明哪些是模型加载成功、临时窗口实测、真实应用实测。不要将未测试的能力标记为通过。
