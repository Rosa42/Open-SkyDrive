# 本机并发负载与进程采样

[run.py](run.py) 对照同一个前台命令在空载、单项负载或三项共载下的性能。前台实验自行记录每帧耗时与质量。包装器只记录资源和实际并发区间。所有输入文本和语音信号都由脚本生成，无屏幕、麦克风或键鼠访问。脚本不下载模型，不启停任何服务。

## 使用方法

在项目根执行。下面的 3 秒等待用于确认采样可用，正式测量时应将 `--` 之后的命令替换为实际前台实验，并为每次运行指定不同输出文件。直接传 Python 解释器及参数，避免套另一层 shell，采样器只测直接子进程。

```powershell
$py = '.\.venv\Scripts\python.exe'
$run = 'benchmarks\sonic_spatial\load\run.py'
$env:OPENBLAS_NUM_THREADS = '1'
& $py -B $run --out "$env:TEMP\spatial-control.json" -- $py -B -c "import time; time.sleep(3)"
& $py -B $run --qwen --voice --sonic --out "$env:TEMP\spatial-load.json" -- $py -B -c "import time; time.sleep(3)"
```

使用项目 Python 3.13 和 `%TEMP%\sky-sonic-lab\pydeps` 中已有的 psutil、safetensors、tokenizers。共载前检查物理内存与显存，资源紧张时拆为单项对照。负载进程会先依次准备并预热每个模型，再用线程屏障同时开始推理与前台实验。前台结束后不再安排新请求，最后一个在途请求可能延迟 JSON 写出。运行前模型缺失或服务不匹配时直接退出。若运行中某个线程失败，JSON 在对应项打印异常类型并返回非零退出码，该组不能当作成功共载。

## 三个独立开关

| 开关 | 实际执行 | 未验证的部分 |
|---|---|---|
| `--qwen` | 检查 127.0.0.1:18084 监听者路径、模型参数与别名，复用 [local_llama.py](../../../scripts/local_llama.py) 的回环 HTTP 请求，Qwen3.8-4B-Q4_K_M 每轮重新生成最多 96 个 token，检查非空返回 | 无请求间隔，代表持续推理压力。请求可唤醒已休眠的 llama-server。未验证规划正确性，输出不参与操作 |
| `--voice` | 通过 [pill_voice.recognizer](../../../scripts/pill_voice.py) 加载本机两线程 Sherpa ONNX 流式识别器。以 100 ms 为目标间隔，送入 16 kHz、100 ms 的低幅合成噪声并真实解码、检查端点 | 无真实谈话，不能代表高语音活动、识别准确率或采集开销。若耗时超期，则按实际完成时间开始下轮 |
| `--sonic` | 复用 [encoder.verify](../../sonic_temporal/encoder.py) 验证 Pro 与基座权重及桌面 ONNX 图。额外校验 heads.safetensors，取出六类训练原型与门槛，核实固定观察菜单未命中专家门槛。并发期用两线程 WorldSeek 文本 ONNX 连续编码状态，和四个缓存候选向量做余弦排序 | 本次使用的临时实验包未包含 Pro heads.onnx。这里只测基座文本编码和零样本排序的计算压力，无法证明与官方推理结果等价，未测专家路由时延或动作效果 |

## 读数

- `wall_ms` 含子进程启动至退出和启动屏障开销。未包含负载预热和清理，不能当作帧延迟。`workloads.*.init_ms` 为每项初始化时间，`warm_ms` 为一次预热调用。
- `workloads.*.rows` 每行依次为开始、结束毫秒和结果。Qwen 结果是输出 token 数，语音是本块实际解码次数，Sonic 是零起始菜单下标。最后一次可能延伸至前台结束后。`overlap_pct` 是调用时间与整个前台窗口的重叠比例，含等待和排队，与 CPU/GPU 忙碌占比含义不同。
- `samples` 约每 200 ms 记录一次。进程项依次为累计 CPU 秒、工作集 MiB、进程启动以来的峰值工作集 MiB。已有 llama-server 的进程峰值可能早于测试开始。`target` 为前台子进程，`server` 为共载 Qwen 的服务，`wrapper` 含采样、语音和文本编码线程。各进程可能共享内存页，不应直接相加。`available_MiB` 为系统可用物理内存。
- `summary.*.avg_cores` 为首末有效采样间 CPU 秒差除以墙钟秒差，除以 `logical_cpus` 可估算整机算力占比。`rss_max_MiB` 是采样到的最大工作集，短时峰值可能漏测。若样本少于两个，不计算该进程汇总。
- `gpu` 为 NVML 第 0 张 NVIDIA 显卡整卡利用率百分比与已用显存 MiB，无可用接口时为 null。利用率由驱动按时间窗统计，连续采样可能重复。后台桌面与其他进程会计入，无法归因于前台视觉或 Qwen。`summary.gpu0` 给出采样平均利用率和最大已用显存。

建议按相同帧序列和参数做两组交错复测。比较前台脚本逐帧记录的 P50、P95、P99、丢帧和质量，并单独检查模型在途区间。共载稳定性和实际可用帧率需由长测确认。
