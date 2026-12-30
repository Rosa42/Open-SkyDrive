# 在已批准的桌面步骤中旁路观察事实

## 接入边界

沿用[系统接入方案](system-integration.md)的第一阶段。仅在调用方显式选择时，给 Adaptive 已批准的单窗口 RealAdapter 增加内存态观察。复用现有 View、已解析的唯一目标和 DecisionMemory。先检验原始时戳能否保留、独立观测能否区分、开启前后执行结果是否一致。关闭时不实例化记忆。不接管药丸、CLI、服务端或用户窗口的任何动作。

* View 的 UIA 与 OCR 分别保留启动读取的原帧序号及单调时间。UIA 的时戳是下界，不能把控件查询结束时间算作采集时间。按现有画面摘要匹配后，在锁内只复制这两个不可变值，锁外继续融合。保留原来的四参数快照兼容性。
* RealAdapter 只在 change 新发布快照时提供一次证据。observe 重复返回同一个快照不触发更新。先直接按步骤解析和前景检查，再在 View 锁外取证。严禁额外读取窗口、模型调用、后台提交、写日志和回调用户代码。permits、派发、独立读回及完成判定保持原路径。
* 只有与当前帧逐一对齐的来源才可写入本次观察。文字控件另要求同帧 UIA。采样超过 150 ms、缓存旧戳、缺戳、帧回退或匹配失败退回未知。成功采集只表示此时见过该目标。两次直接观察且目标身份、控件、窗口范围和局部图块相同才统计持续可见。中间缺帧、换代、目标变化及不同步骤都打断连续性。单次记忆存活上限 1,500 ms。
* 每个适配器单独持有只读记忆。直接使用原始采集序号，不能用运行时版本补帧。只存本次任务随机代号、步骤序号、不透明控件代号、来源、固定状态及时间信息，无原始标签、文案、图片、坐标、进程信息或图块摘要。对外只给固定名称的计数。观察失败、操作开始、取消和关闭时撤销。旁路故障必须隔离，不能改变已授权操作或给拒绝项新增授权。
* 这里没有引入语音或模型。输入修订只代表已批准步骤的切换。界面变化和记忆命中不能充当确认。先测可用观察比例，再评估是否值得在此处运行 Sonic 预编码。

## 验收计划

先在隔离夹具复现缺戳和未接入问题。用两个来源的旧帧和新帧混合，检验 OCR 缓存、UIA 晚到、跳帧、歧义、过期、遮挡、换窗、取消和读回失败。对照开关开启和关闭时，模型收到的字段、发出的动作、回执和终态应相同。核对事实里没有原始敏感数据。独立的临时自有窗口试验受桌面可用性约束，禁止激活或解锁别人的窗口。通过该阶段不代表获得了持续视频跟踪、动作加速或 OSWorld 得分。

## 实装与验证

2026-12-31 在 [View](../../../scripts/screen_control/scene.py) 补上两路原始采样戳。[RealAdapter](../../../scripts/adaptive/real_adapter.py) 支持构造参数 `record_facts=True`。只在发布检查点时比较已解析控件和已计算的图块摘要，没有复制画面或增加锁内推理。[ObservationMemory](../../../scripts/adaptive/observation_memory.py) 使用现有 DecisionMemory，容量为一个当前控件，仅调用观测与回忆，不配置编码器。观察满足条件记为 direct。同一目标的相邻直接观察若连续，另计 continued。unknown 包含 unbound、uia_unaligned、ocr_unaligned 和 expired，独立错误计为 error。记忆不改变模型输入，任何计数都不授予动作。

[离线测试](../../../scripts/test_adaptive_real_adapter.py) 首批 27 项均在实现前失败。实际验证中发现原执行器在单步内有两次权限复核，原先预估少算一次，现按观察、两次复核、独立核验及按需最终读回验证。迟到反例模拟读取后的发布延迟，避免把早于请求的帧当成可交付。两类配置都由原执行器派发并读回，另有观察异常和读回失败测试。定向 141 项通过，Windows 长任务全量通过 753 项和 150 个子测试，4 项需要 Bash 而跳过。第一次隔离全量因 PYTEST_ADDOPTS 的 Windows 反斜线被转义而无法创建临时目录，使用新的正斜线路径复跑通过。新增计数分类后也在主工作树重跑通过。

### 原生窗口结果

首次开启的本机自建窗口测试成功。使用本地 Qwen，Planner 一次、Executor 三次。三次派发分别为原生 Edit 键入、UIA 按钮调用和 OCR 文字点击，路径为 P2/UIA、P0/UIA、P2/OCR。三个独立核验均为 verified，最后由临时应用另查字段、终态和点击次数，目标耗时 21,755 ms。四次快照发布中，旁路接纳两次 UIA 直读，另两次未知，没有接纳 OCR 直读。执行器有自己的原有取证路径。首轮尚未细分 unknown，不能断言哪一路晚到。

关闭开关的两次独立现场对照都在操作前收到 Refused，提交数为零。仅检查临时窗口发现该窗口未取得前台，0、250 和 1,250 ms 三次检查均失败。没有辅助点击、重放或更改系统限制。现场尚缺成对结果和逐原因复验，不能用这一次成功声称稳定性或加速。保留默认关闭。

### 复验

按[原生验收约定](../acceptance.md)准备本地依赖、已运行的本机 Qwen 和空闲可交互桌面。两次现场入口分别在独立临时应用中进行，若不具备所需前台和身份条件即停止。

~~~powershell
$env:PYTHONPATH = "$PWD/scripts;$PWD/src"
$env:PYTEST_ADDOPTS = "--basetemp=.scratch/desktop-observation-$([guid]::NewGuid())"
& .venv/Scripts/python.exe -B scripts/check_long_tasks.py --full
& .venv/Scripts/python.exe -B scripts/smoke_adaptive_real.py --load
& .venv/Scripts/python.exe -B scripts/smoke_adaptive_real.py --live-fixture --record-facts
& .venv/Scripts/python.exe -B scripts/smoke_adaptive_real.py --live-fixture
~~~
