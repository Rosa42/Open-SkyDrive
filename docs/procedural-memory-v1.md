# 程序记忆 V1 使用指南

> 本文对应 `feat/procedural-memory-v1` 专题分支。日常 Windows 药丸请先看 [程序记忆一期](https://github.com/Rosa42/Open-SkyDrive/blob/develop/docs/project-map.md)。`develop` 复用既有技能库提供草稿查重和近期结果提示，未接入本指南的完整执行路径。

[验收报告](../specs/15-procedural-memory/topic-acceptance.md) · [命令与复现](../benchmarks/procedural_memory/README.md) · [设计依据](trajectory-and-procedural-memory.md)

本指南仅适用于 Windows。Android、iOS 和原生鸿蒙的接入边界见[四端设计](../specs/15-procedural-memory/platforms.md)，当前没有移动端采集或执行入口。

V1 解决一个具体问题。一个已批准的 Windows 表单上，操作顺序会影响结果，点击过早也会出错。记录器能独立观察这类流程。后台把编辑顺序、必须等待的状态和失败后可用的观察方法提为候选。审核人拿独立试验验证候选，再明确发布。下一次执行只填用户这次给出的值。

**使用范围**限单业务对象的经典 Windows 原生表单。需要直接子控件、公开且唯一的标签、紧跟标签的非密码 Edit、普通按钮、显示当前状态的 Static 和可用的 UI Automation 接口。采集调用要求应用确实发送可访问性调用通知。先在可重置的无风险应用核实这些前提。浏览器不同站点、远程桌面、多个文档共用同一窗口、任意自绘界面、跨应用全局录制、自由文本推理、相对值变换和后台键盘录制均不在这条路径内。签名相同的窗口内切换业务对象未必可被发现。

本专题分支的药丸和默认看屏路径保持原行为。新入口显式启用后使用 SkyDive 的 Plan、Controller、worker、Journal 及前台互斥。独立命令不启动药丸、本机模型或 OCR。其他入口不会自动得到新规则。首次体验建议先跑下方离屏示例。真人操作与正式前台 UIA 尚待单独验证。

## 1. 在分支根目录准备

PowerShell 示例使用当前机器上主工作树的 Python 环境，只读取依赖。其他机器需可用的 Python 3.13、pywin32、comtypes、Pillow 和项目依赖。下文各条命令共用同一终端配置。另开终端时也要设置。

```powershell
$py = (Resolve-Path '..\Open-SkyDrive\.venv\Scripts\python.exe').Path
$env:PYTHONPATH = 'scripts;src'
$env:PYTHONUTF8 = '1'
$env:PYTHONDONTWRITEBYTECODE = '1'
$memory = Join-Path $env:LOCALAPPDATA 'OpenSkyDrive\ProceduralV1'
& $py -m procedural_memory --help
& $py -m procedural_memory.desktop --help
& $py -m procedural_memory.windows_source --help
```

**离屏自检**使用单独临时目录和本进程专属、不可显示的控件。可直接观察已验证的拒绝如何改变下一次选择。返回的第一例业务结果仍可能标成 unknown，应用明确拒绝是此次程序不合用的证据。第二次是另一个任务和对象。此处替换了桌面传输，不能代表用户桌面已验收。

```powershell
& $py -c "import tempfile,pathlib,json; from benchmarks.procedural_memory.paired import shift; d=tempfile.TemporaryDirectory(); print(json.dumps(shift(pathlib.Path(d.name)),indent=2)); d.cleanup()"
```

## 2. 给一个已知窗口登记公开配置

配置必须人审。不要把对象名、个人信息、密码、完整文档标题或输入样本当作标签。以下 json 只是结构示例。使用时将程序、窗口类、按钮和状态换成被批准应用的真实公开映射，版本按下方命令计算。窗口句柄仅用于本次绑定，不持久化为记忆。配置保存在库外的本机私有目录。

```json
{
  "scope": "example.exe/exampleform",
  "version": "00000000000000000000000000000000",
  "goal": "preview",
  "fields": ["Origin", "Destination"],
  "buttons": ["Preview"],
  "states": {
    "idle": "Idle",
    "checking": "Checking",
    "valid": "Valid",
    "invalid": "Invalid",
    "ready": "Ready"
  }
}
```

```powershell
$profilePath = Read-Host '已审配置文件路径'
$window = Read-Host '获准窗口句柄，十进制或 0x 开头'
& $py -c "import sys,win32gui; from pathlib import Path; from procedural_memory.windows_source import window_image,image_version; h=int(sys.argv[1],0); p=window_image(h); print((Path(p).name+'/'+win32gui.GetClassName(h)).casefold(),image_version(p))" $window
& $py -c "import sys; from pathlib import Path; from procedural_memory.contract import Profile; print(Profile.load(Path(sys.argv[1])).key)" $profilePath
```

程序版本取可执行文件 SHA-256 的前 32 个小写十六进制字符。更新程序、标签、业务目标或状态后需重新核验。字段和按钮各自从 0 编号，合计最多 12 个。每个状态必须能通过唯一公开文字读回。禁止在付款、对外发送、删除等不可逆或敏感场景试验。

## 3. 先独立录制，再后台学习

只在可见的交互终端录制。命令启动后在 12 秒内手动切回授权窗口，保持焦点在允许的输入框或按钮上。记录器不会激活窗口。切回控制台，可按 P 暂停，R 重新授权原窗口，Q 结束。切换窗口、遮挡或进入未知控件可能提前暂停。若应用未提供所需通知，保留缺口，勿补造点击或结果。

```powershell
& $py -m procedural_memory.windows_source --directory $memory --profile $profilePath --hwnd $window --mode demo --seconds 120 --consent
& $py -m procedural_memory --directory $memory sessions
& $py -m procedural_memory --directory $memory learn
& $py -m procedural_memory --directory $memory drafts
```

- `routine` 是一段日常工作，至少两个独立来源组才提正向候选。只有编辑和状态变化、没有可辨认调用时，不能据此断言本次完成。
- `demo` 是一次显式示教。`correction` 可用 `--parent <原会话ID>` 指向同配置、未过期且完整的来源。若要将本次会话作为纠错父源，设定足够完成操作的短时限，保持焦点直至自动结束。切回控制台可能先触发失焦缺口。用 `sessions` 确认 `status` 为 `finished` 且 `has_gap` 为 `false`。关联纠错共享来源组。带 parent 不代表前一个业务对象仍然存在。
- SkyDive 只在执行入口额外授权后写入 `skydive` 会话。自动重复不会增加日常记录的独立票数。独立记录器看到的主体可以是未知，不凭时间接近声称来自手工。
- 需要持续整理时，在单独的控制台执行 `& $py -m procedural_memory --directory $memory daemon --interval 30`。另一控制台的 `worker pause`、`worker resume`、`worker stop`、`worker status` 调整或查看轮次间请求。status 不能证明进程存活。未配置开机自启。

## 4. 独立试验、审核与发布

在 `drafts` 查看 profile、pattern、pattern_id 和 sources，再用 `events <会话ID>` 核查来源。program 是受限编辑顺序和等待前提，guard 是独立的等待或阻止条件，recovery 只能在写入前等校验完成，semantic 是供预览的控件与状态关系。任何候选都不自带执行权。

验证者在另一个可复位对象上实际执行干预和空白对照，逐项观察前态、动作、后态和独立效果数。报告用 UTF-8 JSON，字段如下。没有真实结果不得发布。需要报告格式示例时，参考 [Proof 和 Trial](../scripts/procedural_memory/release.py) 及 [独立夹具验证](../benchmarks/procedural_memory/paired.py)。不得拿示例试验代替其他应用证据。

| 报告字段 | 填写方法 |
|---|---|
| profile、pattern、sources | 分别取当前候选的 profile、pattern_id、sources。证据改变后重新生成。 |
| checked | 证据闭合后、完成独立验证时的 UTC 毫秒。报告有效期不足 7 天。 |
| trials | 每条含 run、before、action、after、effects。run 为独立试验分配的 32 位小写十六进制 ID，不能重用来源 ID。 |
| 基本对照 | 需要校验的以 valid 为起点，无校验以 idle 为起点。invoke 后为 ready，效果数 1。wait 后原状态不变，效果数 0。 |
| 额外对照 | 等待条件为 valid 时增加 checking → wait → valid，效果数 0。guard 和 recovery 再增加触发态 → invoke → invalid，效果数 0。invalid 守卫的基本对照从 valid 开始。 |

核对全部样本、作用域、来源和失败是否确实无副作用。程序只核对报告绑定、时间、互斥与结果组合。文件由受信审核人提供，未经签名的报告无法自行证明真实发生。命令输出 JSON，可读取返回的 memory_id 及版本记录。

```powershell
$pattern = Read-Host '已审批的 pattern_id'
$proof = Read-Host '独立试验报告路径'
& $py -m procedural_memory --directory $memory publish $pattern --profile $profilePath --proof $proof --approve
& $py -m procedural_memory --directory $memory memories
```

默认随最早关联来源到期。仅在另有长期保留授权时添加 `--retain`。手动撤回来源仍使其派生版本失效。更新程序可在 publish 加 `--replace <旧版本ID>`。同一配置、同一按钮，每类活跃的程序、描述和恢复各限 20 个，达到上限需先审查旧项。适用守卫全部检查。

## 5. 在线执行和反馈

在业务系统给同一个对象分配稳定、不含原文的 32 位小写十六进制编号。任务号同样由调用者分配。只有确实全新的意图才生成新号，重启、换窗口、回执丢失都必须保持原号。不要用换库、换号或还原旧备份的办法重试。执行器不能从窗口句柄推断业务对象。

```powershell
$objectId = Read-Host '当前业务对象的既有不透明编号'
$taskId = Read-Host '本次意图的稳定不透明编号'
& $py -m procedural_memory.desktop --directory $memory --profile $profilePath --hwnd $window --button 0 --object $objectId --task $taskId --record
```

1. 复核可见的窗口、对象、目标、程序版本、守卫与动作预览。无适用程序时会按配置原顺序填写并保留所有适用规则。若这不符合当前意图就取消。
2. 按配置的字段顺序在终端输入本次参数。参数不回显。即使程序调整执行顺序，值仍按字段槽绑定。输入框必须为空，每项支持 1–256 个非敏感可打印字符。
3. 可移除 `--record`。带此参数时需另输 RECORD 授权采集。最后输 RUN 授权执行，其他回答取消。12 秒内手动切回选定窗口，焦点放在允许的控件上，勿再编辑或切换对象。
4. Ctrl+C 可取消命令，派发时按住 Esc 可让工作进程停止继续发送。已发出的操作不能撤销。结果以核验和实际对象状态为准，不能因进程退出就认定没有写入。

| 状态 | 处理 |
|---|---|
| verified | 已核验每个输入和调用后的预期状态，并记入共享与业务账本。该判断以已审应用的状态语义为限。 |
| blocked、refused、cancelled | 停止。先用 recent 核查已产生的效果，尤其是分步填写后停止。 |
| active、unknown 或 review_required | 保持未决，在外部核实业务对象与实际副作用。不得补发。 |
| reviewed | 人工已对账。原任务不可再用，且这条记录不计成功。 |

```powershell
& $py -m procedural_memory --directory $memory recent --limit 10
$mid = Read-Host 'recent 中实际使用的记忆版本 ID'
& $py -m procedural_memory --directory $memory stats $mid
& $py -m procedural_memory --directory $memory feedback $mid $taskId up
```

显式差评用 down，每次已用运行每个版本一票，允许改评。候选曝光没有票。成功率只除以已知结果，好评率只除以已评价运行。分母为空时为 null。业务结果未知而应用已明确拒绝时，可以给此次程序记失败，业务对象仍锁定待核对。统计异常不重发效果。出现 `feedback_gap` 或 `recording_gap` 时，应将统计或轨迹视为不完整。

只有完成外部核查后，才执行 `reconcile <任务ID> --confirmed`。它只处理该库的业务账本。看屏共享 Journal 如仍有 pending、sent 或 unknown 项，还需按原看屏流程人工核对。对账不自动继续、不自动撤销表单里的部分编辑。

## 6. 日常维护

以下均为 `& $py -m procedural_memory --directory $memory` 之后的子命令。命令间不要拼接执行。

| 目的 | 命令 |
|---|---|
| 检查证据 | `review <验证ID>`、`events <会话ID>` |
| 轮转查看未使用程序 | `preview --profile <路径> --turn 0`，后续更换序号，只读 |
| 暂停程序 | `disable <记忆ID>` |
| 重新独立验证 | `revalidate <记忆ID> --profile <路径> --proof <新报告> --approve` |
| 恢复仍有授权的直接前版 | `rollback <当前记忆ID> --approve` |
| 永久停用版本 | `revoke <记忆ID> --confirmed` |
| 撤回同源会话和派生物 | `delete <会话ID> --confirmed` |

一个库包含独立的 traces、catalog、reviews、effects 和可选 learner SQLite 文件。共享看屏日志继续使用原位置。勿把库放在工作树或同步盘。保护工具检查本机目录权限和链接。一个库必须由同一个受信用户管理。不要在运行中还原备份。不同库混用会被拒绝，同库整体回退不能靠身份检查发现。

每次采集最长 30 分钟。轨迹库限制 256 MiB，含其索引和切片。事件可访问期按同源最早时点 7 天计算，物理清理需要 learn 或 daemon 实际运行。未授权长期保留的版本即使后台停机也要在执行前复查到期。删除中断时立即停止展示和录制，下一轮维护再清理。失去原始库时仍能查看目录、暂停或撤销版本，恢复完整配套数据后才可处理完整来源删除。共享执行凭据和最小防重标记独立保留。用户自行保存的验证文件、快照与备份不随库自动消失。

动态排序只用于同一配置、按钮和全字段授权相容的程序。守卫不参与频次淘汰。近期未知占比过高时需独立复核，不能将沉默当成肯定。排序解释、具体阈值、误差与不可用范围见[实验报告](../specs/15-procedural-memory/topic-acceptance.md)。
