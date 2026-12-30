# 运行与复核

从项目根的 PowerShell 执行。所有命令只读本地画面，无抓屏、DOM、游戏接口、麦克风、键鼠或远程推理。分析代码默认不发起网络访问。可选共载包装器会请求已有的本机回环服务，参数均为合成文字。脚本没有写入产品配置。初次加载会读取并校验模型，耗时数秒至数十秒。

## 按录制时间运行异步版

先准备下文的 CUDA 环境。每个输入文件夹包含一份 `frames.json`。回放时只传入 BGR、原始序号、原始到达时间。可单独传入自己的录制根目录和子目录名。使用 `--half` 时要求 JPEG 长宽为偶数。下面第一条用已有的一段录屏跑匿名模型。第二条单独指定 15 词菜单，仅用于评测。运行输出在临时目录中，替换目录可保留多次试验。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cuda
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $out | Out-Null
& $py -B "$d\paced.py" --root $frames --scenes E3 --count 220 --out "$out\anonymous" --fixed --half --worker-warm --lag-ms 45 --hz 5
& $py -B "$d\paced.py" --out "$out\trial" --fixed --half --worker-warm --size mid --lag-ms 45 --hz 5 --menu "$d\evaluation\menu.json"
& $py -B "$d\audit_live.py" "$out\trial.json.gz"
```

- `trial.json` 包含各段频率、延迟分位数、替换及失效计数。`trial.json.gz` 是 UTF-8 压缩 JSON，含原始像素变化包、独立事件队列交付序号、位置与语义状态、每次推理的时间及拒收原因。坐标已恢复为源图单位。回放不持久化全部向量，内存接口 [Live.latest()](live.py) 同时返回最新状态和以轨迹编号索引的 Slots、LM。仅在使用时取值，并检查有效期。需要导出逐对象数组时可用下文的顺序版。
- `--fixed` 使用固定图 CUDA 路径。取消它可测常规 ORT 路径。无需改代码即可指定 `--hz 3`。它调节工作频率，不改 150 ms 位置有效期、500 ms 历史外观上限或像素采样。`--track-hz` 默认 30，`--period` 默认 4，按实际处理的位置帧计。`--lag-ms 45` 表示当解码前排队超过 45 ms 时只保留最新已到达 JPEG，源序号缺口使连续性失效。默认 0 表示全解码。
- 评分单独读取本研究的标注与原始时间清单，仅适用于对应的 5 个场景。自有录屏可以直接回放，不能套用本研究的标注。若要复查已保存证据，使用以下命令，无需启动模型或服务。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cpu
& $py -B "$d\test_spatial.py"
& $py -B "$d\test_live.py"
$traces = (Get-ChildItem "$d\results\live" -Filter "*.json.gz").FullName
& $py -B "$d\audit_live.py" --check @traces
& $py -B "$d\verify_results.py"
```

### 重做按时钟的各组实验

用已运行的项目本地 llama-server 才能复测两组共载。其余组没有请求语言服务。`--worker-warm` 将预热移到实际推理线程，另计每段启动时间。回放每段都会创建新工作线程，第一版在主线程预热，保留作对照。初次 `main5` 在加入延迟上限选项和暂停归档对象循环垃圾回收前运行，现脚本可以重跑相同的全解码策略。不同主机负载无法逐时刻复现。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cuda
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
New-Item -ItemType Directory -Path $out | Out-Null
function Invoke-SpatialReplay([string]$name, [string[]]$options, [switch]$shared) {
    $loads = @()
    if ($shared) { $loads = @('--qwen','--voice','--sonic') }
    & $py -B "$d\load\run.py" @loads --out "$out\${name}_load.json" -- $py -B "$d\paced.py" --fixed --half --menu "$d\evaluation\menu.json" --out "$out\$name" @options
    if ($LASTEXITCODE -ne 0) { throw $name }
    & $py -B "$d\audit_live.py" "$out\$name.json.gz"
}
Invoke-SpatialReplay main5 @()
Invoke-SpatialReplay bounded5 @('--lag-ms','45')
Invoke-SpatialReplay mid5 @('--lag-ms','45','--size','mid')
Invoke-SpatialReplay shared5 @('--lag-ms','45') -shared
Invoke-SpatialReplay balanced @('--lag-ms','65','--worker-warm','--track-hz','20') -shared
Invoke-SpatialReplay mid3 @('--lag-ms','45','--worker-warm','--size','mid','--hz','3')
```

下列诊断直接输出到本研究的 `results/live` 和 `figures`。主档向量对照会读取先前生成的 CPU 缓存。若已清除临时缓存，先运行基础实验的 main 和 holdout。运行时的异步原型没有该依赖。

```powershell
& $py -B "$d\fixed_check.py" main
& $py -B "$d\fixed_check.py" mid
& $py -B "$d\plot_live.py"
```

## 先生成自己的观测

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cpu
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
& $py -B "$d\demo.py" "$frames\A2" $out --start 437 --count 12 --key-every 10 --period 3
Get-Content -LiteralPath "$out\states.jsonl" -First 1
```

不传词表时，输入只含像素、时间和序号。画面来自任意图片文件，或一个包含 `frames.json` 的文件夹。目录清单为按时间排列的数组，每个元素提供 `i`、`file` 和单调递增的 `arrival_ms`。单张图片的时刻为 0。回放按顺序计算，不模拟实时调度。示例只用文件夹名定位数据，模型和跟踪器都拿不到任务名。输出目录请选新位置，重跑同一目录会改写同名结果。

- `states.jsonl` 每帧一条。坐标为原图像素半开 XYXY，中心为框中心，速度为屏幕 px/s，正方向向右、向下。时间基于文件到达记录，不能当成物理世界时间。首次出现、断流、切换代际时速度为空。对象未进入本帧假设集就发出丢轨事件，无法判定它是否仍被遮挡。传播帧的 `visible` 仅指局部外观检查通过，`source=propagated` 明示未重分割。
- `vectors-N.npz` 是第 N 帧的一批真实描述向量。`ids` 与二维数组 `slots`、`lm` 的行对应，分别为 512 和 768 维。使用 `np.load(path, allow_pickle=False)` 即可读取。`feature_seq` 指出处，只有同帧同模型同坐标系的簇号可比较。带过来的旧向量最长保留 500 ms，外观变化或丢失时丢弃。过期位置不得用于动作。若重建后尚未到下一语义帧，保留未知。没有候选时不调用网络。
- `--key-every` 按帧号控制语义重算，`--period` 控制通用轮廓重建。两个开关均为正整数。默认 10 和 3。重建时输出简化多边形，不代表精细掩码。`relations` 为每个候选的最近邻去重边，`gap_px` 计算两个轴上框之间的非负净距离，包含、重叠时可为零。相同簇是外观假设，不代表同一实例。
- `--size` 可选 tiny、main、mid、native，对应 192×144、480×288、672×432、960×672。前面三档是改图实验。CPU 为默认设备。用 `--menu` 指定外部词表 JSON（键为显示名，值为文本描述）可得到候选项。前两名余弦差小于 0.03 时标记 `defer`，未经概率校准。即使差距很大，`type` 和 `role` 仍为 unknown。不得把 `candidate` 当作确认事实。

## GPU 与离线依赖

本轮复用当前工作区的 Python 3.13、NumPy、OpenCV、ONNX、Pillow、psutil、tokenizers，以及兄弟目录 [encoder.py](../sonic_temporal/encoder.py)、[delta.py](../sonic_temporal/delta.py)。使用 [env.ps1](env.ps1) 只设置当前 PowerShell 进程的环境。它引用主虚拟环境、已有临时依赖目录与 OCR 环境里的库。在独立环境中可参考三帧实验使用的版本，NumPy 2.6.0、opencv-python-headless 5.1.0.95、Pillow 13.0.0、onnxruntime 1.24.4、tokenizers 0.23.3、psutil 7.2.2 和 onnx 1.24.0。设备包装器要求 Windows。出于复现考虑，本机的 CUDA 12.8 与 cuDNN 9 DLL 目录来自已有 PyTorch 环境，可以用 `-CudaLib` 指向另一份兼容依赖。无需导入 PyTorch。不要给同一 Python 环境叠装三个 ORT 包。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cuda
$out = Join-Path $env:TEMP ([guid]::NewGuid().ToString())
& $py -B "$d\demo.py" "$frames\E3" $out --device cuda --size native --start 215 --count 5 --menu "$d\evaluation\menu.json"
```

[设备对照](device.py)和原型共用 CPU、CUDA、DirectML 三种入口。DirectML 使用 `. .\benchmarks\sonic_spatial\env.ps1 dml`，命令行给 `--device dml`。选中的 GPU 提供器未成功初始化会报错。语言图允许部分节点分配给 CPU。参见 [CUDA 依赖表](https://onnxruntime.ai/docs/execution-providers/CUDA-ExecutionProvider.html)和 [DirectML 执行配置](https://onnxruntime.ai/docs/execution-providers/DirectML-ExecutionProvider.html)。本次用 CPU、CUDA、DirectML 各自的 1.24.4 发行包。两份 GPU 包只装在临时目录，未改现有虚拟环境。临时目录被清理后，准备阶段可从已保存的 Windows cp313 wheel 恢复。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cpu
& $py -m pip install --no-index --find-links .\wheels --no-deps --target "$env:SPATIAL_CACHE\cuda" onnxruntime-gpu==1.24.4
& $py -m pip install --no-index --find-links .\wheels --no-deps --target "$env:SPATIAL_CACHE\dml" onnxruntime-directml==1.24.4
```

以上离线安装示例假定已有 wheel 目录，本次从 PyPI 到临时目录安装。主权重在 `%TEMP%\sky-sonic-pro-probe`，不会随报告分发。需保留 Pro 的两份权重、WorldSeek 基座和桌面 ONNX 目录，文件清单与 SHA256 由 encoder 模块校验。低内存机器应串行运行。临时缓存含真实画面派生特征和 ORT 节点追踪，按屏幕数据管理。

## 复做实验

这些命令会重写本专题的同名测量文件。要保留两轮结果，先复制整个专题目录到同级新目录，并相应修改 env.ps1 的目录名。另需 5 个场景的原片与时间记录、指定第五关图片。正式推理不依赖这些实验样本或标注。建议先执行轻测。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cpu
& $py -B "$d\test_spatial.py"
foreach ($mode in 'main','native','tiny','holdout','large') {
  & $py -B "$d\capture_maps.py" $mode
  if ($LASTEXITCODE -ne 0) { throw $mode }
}
& $py -B "$d\prefix.py"
& $py -B "$d\conditional.py"
& $py -B "$d\evaluate.py"
& $py -B "$d\separation.py"
& $py -B "$d\figures.py"
& $py -B "$d\load\run.py" --out "$d\results\cpu_resource.json" -- $py -B "$d\replay.py"
& $py -B "$d\device.py" main cpu -n 10
```

- main 生成开发集与几何变换和局部改动反例。native、tiny 生成旧测试帧，holdout 补 B1，large 补全部 27 帧原生网格。临时缓存只供评测，按输入版本分目录，换片后须重新提取。前缀脚本每个深度启动独立解释器，且数值对照 main 缓存。
- evaluate 额外读取 [YOLOE 的固定输出](external/results.json)做双网络对照。如需替换原片必须独立重跑[外部候选实验](external/README.md)并同步更新标注。figures 使用 Windows 微软雅黑，PCA 轴符号已固定，浮点差别可能改变相近主成分。replay 只跑变化与位置路径，逐帧原始数组依次为序号、到达毫秒、变化计算、跟踪、内存 JPEG 到状态毫秒、候选数、是否重建、变化区域数。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 dml
foreach ($mode in 'main','native') { & $py -B "$d\device.py" $mode dml -n 10 }
. .\benchmarks\sonic_spatial\env.ps1 cuda
foreach ($mode in 'main','native') { & $py -B "$d\device.py" $mode cuda -n 15 }
foreach ($mode in 'main','mid','native') { & $py -B "$d\deploy_check.py" cuda $mode }
```

可选并发试验需要正在本机运行、可核验的指定 Qwen、Sherpa 语音模型和 Pro 原型门控权重，具体负载见[共载说明](load/README.md)。执行失败时检查各项错误与重叠时段，不能将缺少负载的结果计入。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cpu
& $py -B "$d\load\run.py" --qwen --voice --sonic --out "$d\results\concurrent.json" -- $py -B "$d\replay.py" --tag _load
. .\benchmarks\sonic_spatial\env.ps1 cuda
& $py -B "$d\load\run.py" --qwen --voice --sonic --out "$d\results\gpu_concurrent.json" -- $py -B "$d\deploy_check.py" cuda main --tag _load
```

联合回放使用同一条流，包含 GPU 关键帧和 CPU 位置更新。最后一条命令只读检查已保存的原始数据、图片、链接、指标分母和向量维度。它核对本次快照，换了输入或模型后旧断言可能不再适用。

```powershell
. .\benchmarks\sonic_spatial\env.ps1 cuda
& $py -B "$d\joint.py"
& $py -B "$d\demo.py" "$frames\A2" "$d\results\anonymous" --device cuda --size native --start 437 --count 4
& $py -B "$d\verify_results.py"
```
