# 本地语音证据与画面对齐

## 采集边界

- 仅限评测器新启动的同步 Playwright Chromium。每轮独占一个浏览器、一个离线上下文和一个页面。启动时移除 Playwright 默认的 `--mute-audio`，可能听到该页正常播放的声音。保持系统音量和静音状态不变。
- 第一版用浏览器级 `SystemInfo.getProcessInfo` 查询主进程号。第二版仅从当前 Python 进程的直接子进程中查找唯一的本地 Playwright 驱动，再核对其 Chromium 子进程、启动指定的可执行文件和父子关系。Windows [应用回环](https://learn.microsoft.com/en-us/samples/microsoft/windows-classic-samples/applicationloopbackaudio-sample/)按该进程及其子进程采集，要求 Windows build 20348 或以上。它的隔离单位是进程树。切勿复用工作浏览器、添加扩展或创建第二个页面。发现页面关闭、额外页面或上下文时停止。
- 不读取 DOM、脚本、请求、媒体文件、麦克风或系统混合输出。无设备级回退。PCM 以单声道 16 kHz 16 位在有界内存队列中流转，结束时丢弃。语音文本属于观察证据，不能当作可直接执行的命令。
- 识别使用本机 `sherpa_onnx` 2.0.4 和 `.tools/speech` 下的 `tokens.txt`、`encoder.int8.onnx`、`decoder.onnx`、`joiner.int8.onnx`。CPU 两线程。先加载模型，顺序任务可复用权重，每轮重建音频和语音状态。

## 接入

```python
from arena_audio import ArenaAudio, load_recognizer
from arena_host import ArenaHost
from speech_context import SpeechContext

model = load_recognizer()
with ArenaHost(chrome=chrome) as host:
    instruction = host.prepare(task)
    speech = SpeechContext()
    with ArenaAudio(host.browser, model) as audio:
        host.start()
        frame = host.grab()
        speech.update(audio.poll())  # 每帧或更频繁地消费。若控制器内部已 update，直接交给控制器。
```

只有公开说明、截图及语音证据进入策略。禁止把浏览器对象、任务编号和文件路径传给策略。观察循环按顺序消费事件，异步决策时保存 `speech.revision`，提交动作前再次消费事件并检查版本一致、`speech.ready` 且目标在当前画面仍有效。

| 事件 | 含义与处理 |
| --- | --- |
| `onset` | 连续约 25 ms 能量过阈值，临时阻止动作。音效也可能触发。 |
| `partial` | 同一 `utterance_id` 的增量假设，修订覆盖旧文本，不拼接。 |
| `final` | 识别器判定句末。空结果取消未成句的能量触发。 |
| `gap` | 设备断续、时钟异常或输入队列丢包，清空上下文，旧提案失效。切入播放时也可能出现。 |
| `error` | 终止本轮语音。停止依赖语音的执行并记录失败。 |

`text` 返回最近三句，可能包含尚在修订的最后一句。`sentences` 保留起止时间和确认状态。[WASAPI GetBuffer](https://learn.microsoft.com/en-us/windows/win32/api/audioclient/nf-audioclient-iaudiocaptureclient-getbuffer) 的 QPC 时间戳换算为毫秒，与视觉端 `perf_counter() * 1000` 同源。`t0_ms` 是能量起点，弱信号可能未知。`end_ms` 是处理到的音频边界，包含句末等待。`published_ms` 是事件可用时刻。

`state_at_onset(states, speech.onset_ms)` 在按时间排列的视觉历史中查询起点之前最近的有效状态，默认最多回看 120 ms。未知时间、跨流、跨 epoch、画面过期或基线重建均返回 `None`。保留足够长的状态历史以覆盖识别耗时。查询结果仅供回忆。

## 复核

在项目根目录运行。首条测试只依赖 NumPy 和标准库。最后一条显式启用播放，会用本机 Windows 离线中英文语音在内存生成两句测试音频，在独立的空白 HTML 页面中播放并核对转写。要求已安装对应语音和 Playwright 的 Chromium。

```powershell
$env:PYTHONPATH = "$PWD\.venv\Lib\site-packages"
$python = ".\.scratch\arena-edge\.venv\Scripts\python.exe"
$test = ".\benchmarks\semantic_perception\test_arena_audio.py"
& $python -B $test -v
$env:ARENA_CHROME = "$env:LOCALAPPDATA\ms-playwright\chromium_headless_shell-1228\chrome-headless-shell-win64\chrome-headless-shell.exe"
& $python -B $test --smoke
```

本机两轮合成语音分别收到 864 和 832 个包，均完整识别两句。以首轮各自能量起点计，英文和中文首个片段分别约 938 和 886 ms，句末结果分别约 3334 和 3288 ms。

另对两个本地任务做短时链路检查。C1 开始后约 1.95 秒出现能量事件，2.81 秒出现首个片段，4.27 秒确认一句后即停止。E2 前 15 秒收到 110 字符的第一句和 62 字符的后续未确认片段。两次只检查事件和长度，未记录原文，也未校验整轮音轨完整性、真实语义、识别准确率、音画偏差或闭环成绩。
