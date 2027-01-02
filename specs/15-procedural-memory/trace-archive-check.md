# 轨迹采集与后台归档的独立验证

```mermaid
flowchart TD
    A{共享资源空闲吗} -->|否| B[暂停本次检查]
    A -->|是| C[校验固定镜像、清单并重新检查占用]
    C -->|仍空闲| D[真实 OSWorld 来宾 · 固定动作]
    C -->|忙| B
    D --> E[本机事件日志与宿主帧摘要]
    E --> F[检查回执、顺序、逐步观测和来宾退出]
    C -->|空闲时另启快照| T[题外 GTK 色块对照]
    T --> U{颜色和标题均已核验吗}
    U -->|是| V[确认测试窗口响应]
    U -->|否| W[保留失败证据，禁止计为成功]
    C -->|独立保存诊断| E1[临时目标与同名对照]
    E1 --> E2[单次保存后独立进程读回双文件]
    G[24 对冻结合成片段] --> H[本地模板与规则]
    G -->|只发片段与引用| I[OpenCode Go · DeepSeek V4.1 Flash 1214]
    I --> J[本机核对引用与证据]
    H --> K[逐对比较分类和误合并]
    I --> K
    J --> K
```

两组证据分别回答「动作发生后，能否从磁盘复核全过程」与「两段经历是否可以归为同一种方法」。真实来宾不调用模型。归档对照不读取来宾、药丸或私有程序库。两条链路均不发布技能，也不改变产品默认配置。

**后续实测**　见[P0 实施记录](p0-results.md)、[计划](p0-trace-integrity.md)与[试验清单](p0-cases.csv)。VS Code 已取得一次磁盘写入与同名对照双证据，GTK 仍因未见目标色保持未决。下文是首轮记录。当时暂停的 GTK 复跑已单列为 D0，保留各轮原始结果。

## 后台归档对照

2027-01-02，OpenCode Go 模型列表将 `deepseek-v4.1-flash` 映射为 DeepSeek V4.1 Flash 1214。响应返回同一接口 ID。云端只收到 24 对人工构造的表单片段、匿名引用和判别要求，未收到标准答案、分组、真实轨迹或屏幕。调用 1 次，HTTP 200，用时 3.189 秒，输入 2,087、输出 387 tokens。费用未返回。回包中 24 对的引用和标签均有效。

| 方法 | 五类关系判对 | 正确合并 | 误合并 | 证据不足时正确保留未知 |
| --- | ---: | ---: | ---: | ---: |
| 仅看动作模板 | 5/24 | 4/4 | 10 | 1/4 |
| 本地规则 | 17/24 | 4/4 | 0 | 4/4 |
| DeepSeek | 21/24 | 4/4 | 2 | 4/4 |
| DeepSeek 加本地校验 | 21/24 | 4/4 | 0 | 4/4 |

五类关系为相同程序、不同路径、异常恢复、应分开、证据不足。误合并指把其余 20 对误判为相同程序。加校验后相对规则有 **6 对纠正、2 对退步**。其中 4 对恢复案例识别出 3 对。两次误合并都是目标相同、路径不同，校验将它们降为未知，仍需复核。因此可先让模型辅助标注恢复和别名，保留本地证据约束与人工审核。

[前次回执](../../benchmarks/procedural_memory/results/semantic.json)与[本次回执](../../benchmarks/procedural_memory/results/semantic_1214_repeat.json)使用相同的请求摘要和样本摘要。云端原判有 4 对变化，正确数从 18 变为 21，误合并从 6 变为 2。重复测量共享 24 对样本，不能据此证明模型升级、真实后台归档收益或 OSWorld 提分。这里的规则是受限比较器，实际的 [挖掘器](../../scripts/procedural_memory/mining.py)另由本地测试验证。

## 真实来宾的采集检查

在 Windows 主机上通过 QEMU 隔离运行 Ubuntu。上游固定为 `ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42`，选既有小规模清单中第一道可离线配置的 Chrome 开发题。入口使用宿主的 `qemu_guest` 和 `verified_schedule`，配合专题分支 [verified_adapter.episode](../../benchmarks/decision_studies/osworld-verified/verified_adapter.py)。此检查不依赖 VMware，也不证明两种虚拟化环境等价。

[采集入口](../../benchmarks/procedural_memory/osworld_trace_probe.py)在单次启动的快照中固定运行等待、Esc、等待、结束。四步各有准备和观测事件，按键额外要求派发和来宾确认，共 10 条。每条只保留步骤编号、动作类别、阶段与帧摘要，写入即刷新。宿主在策略入口和上游 step 返回处另算帧摘要，使用[回执核验](../../benchmarks/procedural_memory/pilot/receipts.py)复核顺序、相邻帧和完整性。相同画面仍可构成一次新观测。命令成功、像素变化和业务成功分别统计。

只要有未决派发、截断、帧链断裂、缺少终态评分或未确认来宾退出，就不通过整条检查。上游任务分值单列。固定脚本不读取任务内容，也不参与技能学习。此处测的是来宾回调，Windows `TraceStore` 与 UIA 采集另验。

| 对照 | 步数 | 事件 | 来宾确认 | 动作后观测 | 画面变化 | 冷启动 / 全程 | 终态分 |
| --- | ---: | ---: | ---: | ---: | ---: | ---: | ---: |
| [静态记录](../../benchmarks/procedural_memory/results/osworld_trace_static/events.jsonl) · [宿主证据](../../benchmarks/procedural_memory/results/osworld_trace_static/host.json) | 4 | 10 | 1 | 4 | 0 | 62.81 / 165.08 秒 | 0 |
| [查找快捷键](../../benchmarks/procedural_memory/results/osworld_trace_find/events.jsonl) · [宿主证据](../../benchmarks/procedural_memory/results/osworld_trace_find/host.json) | 6 | 16 | 2 | 6 | 0 | 62.78 / 168.50 秒 | 0 |

两次都是同一开发题的固定动作诊断，分别使用新快照。全程从开始启动来宾计到确认退出，另有启动前镜像校验。两次共 10 步、26 条事件和 3 次输入确认，磁盘复算均通过。第二次使用等待、Ctrl+F、等待、Esc、等待、结束。两次按键后的等待各增加 1 秒。所有画面摘要相同，不能确认查找栏打开或关闭，也无法区分焦点、应用就绪和截图刷新问题。上游任务均未完成。此处不报告模型成功率。

第一轮上游评分器向本机终端打印了一行比较文本。采集档案只写白名单字段，未记录该文本。后续入口在执行回合时也屏蔽上游的标准输出和错误输出。

### 单独验证可见变化

在第三个新快照上只启动[题外 GTK 测试窗口](../../benchmarks/procedural_memory/guest_signal.py)，验证初始颜色和标题后点击一次。首次[事件日志](../../benchmarks/procedural_memory/results/osworld_trace_pad_incomplete/events.jsonl)记录了 3 步、8 条事件和 1 次输入确认，点击后帧摘要变化，后两帧保持不变。**效果核验未通过。** 四个采样点没有全部符合目标颜色，首次代码在颜色失败时短路，未读到独立标题证据。只保留事件日志，不补造 `host.json`，不计入前两次任务或成功样本。

现已分别读取颜色和标题。新检查要求两者都成立，且前后画面确有变化。真实来宾复跑因共享实验环境被另一轮迁移评测占用而暂停。回归测试覆盖拒绝缺失回执、错误归分、重复派发、截断和伪造字段。两次开发题、一次题外检查的临时差分盘均已按本次创建时间与退出时间核对并清理，保留原有镜像和其它任务文件。

### 本地测试

通过 162 项测试及 24 个子测试。包含独立 Windows 消息窗口实测、受限窗口适配器的离线测试、SQLite 轨迹存储、后台挖掘、归档重算、来宾回执和云端对照的离线复核。负例测试通过表示验证器拒绝了无效记录。真实来宾中的题外窗口仍缺少一次效果核验成功的证据。

## 复核和重跑

在程序记忆专题工作树根目录执行。以下回放均不联网，也不需要模型凭据。最后一条测试命令使用 Windows 上装有 pytest 和 Pillow 的项目环境。

```powershell
python -m benchmarks.procedural_memory.semantic_probe --replay benchmarks/procedural_memory/results/semantic.json
python -m benchmarks.procedural_memory.semantic_probe --replay benchmarks/procedural_memory/results/semantic_1214_repeat.json
python -m benchmarks.procedural_memory.osworld_trace_probe verify benchmarks/procedural_memory/results/osworld_trace_static
python -m benchmarks.procedural_memory.osworld_trace_probe verify benchmarks/procedural_memory/results/osworld_trace_find
$env:PYTHONPATH = "$PWD/scripts;$PWD/src;$PWD/benchmarks/decision_studies/osworld-verified;$env:PYTHONPATH"
python -m pytest -q scripts/test_pm_semantic_probe.py benchmarks/procedural_memory/test_pm_archive.py scripts/test_pm_mining.py scripts/test_pm_trace.py scripts/test_pm_windows.py scripts/test_pm_capture_cost.py benchmarks/procedural_memory/test_osworld_trace_probe.py benchmarks/decision_studies/osworld-verified/test_verified_adapter.py
```

云端再次采样须在授权范围内显式执行 `python -m benchmarks.procedural_memory.semantic_probe --cloud-synthetic-only --output <新文件>`，凭据仅通过子进程的 `OPENCODE_GO_API_KEY` 提供。不要在仓库中保存密钥。实际请求和样本均校验冻结摘要，禁用重定向。实时回包还要检查模型 ID。旧回执保留原始字段。

真实来宾只在实验机空闲时运行。下例使用本机已安装的独立环境和相邻宿主工作树。每次指定新的输出目录。将 `--variant static` 分别替换为 `--variant find` 或 `--variant pad` 选择查找快捷键或题外色块。离线 `verify` 只读取输出目录中的 `events.jsonl` 和 `host.json`，不启动来宾。

```powershell
$lab = 'E:\AI\Open-SkyDrive-OSWorld'
$hostRoot = (Resolve-Path ../Open-SkyDrive).Path
$upstream = Join-Path $hostRoot '.scratch/OSWorld-Verified-pinned'
$out = Join-Path $lab ("pm-guest-" + [guid]::NewGuid().ToString('N'))
& "$lab/env/Scripts/python.exe" -B -m benchmarks.procedural_memory.osworld_trace_probe run $out --runtime $hostRoot --repo $upstream --lab $lab --variant static
if ($LASTEXITCODE -eq 0) { python -m benchmarks.procedural_memory.osworld_trace_probe verify $out }
```
