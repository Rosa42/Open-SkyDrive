# T015 轨迹与程序记忆的四端设计

**当前只交付 Windows。** Android、iOS 和原生鸿蒙（HarmonyOS）属于后续投放目标。本期不创建移动端工程、空适配器、权限申请、后台服务或同步通道。下面区分已经落地的 V1 接口和下一端接入时需要满足的条件。

## 同一任务在不同平台上怎样完成

假设用户示教了一次路线预览。下次用户给出新的起点和终点，希望看到对应路线，且只触发一次预览。

| 需要记住的事实 | Windows 经典表单 | 未来有业务接口的应用 |
|---|---|---|
| 目标与参数 | 把这次的起点、终点绑定到已审字段 | 按语义把这次的参数传给已声明的预览动作 |
| 何时能执行 | 等待同一窗口从校验中变为有效，校验失败时停止 | 接口若原子校验参数，应验证这一保证，缺少保证时需另查前置条件 |
| 什么算完成 | 派发后独立读回当前字段和新出现的预期状态 | 重新查询同一对象、本次请求产生的预览，核对输入和结果版本 |
| 缺能力时 | 目标不唯一、读不回或权限变化时停止 | 只有打开页面的能力时可提示用户操作，不能记一次自动成功 |

起点在 Windows 可能是第 0 个字段，在另一端可能排第二。把 `0`、窗口坐标或按钮标题原样带过去会填错对象。共用的是目标、参数意义、约束和判据。各端可以实现不同的操作步骤。

## 当前代码边界

| 责任 | 现有实现 | 边界与失败处理 |
|---|---|---|
| 表达经验 | [symbols.py](../../scripts/procedural_memory/symbols.py) 的 `Pattern`、`Draft`、状态词和来源 ID | 只检查有限词表、槽位范围和证据格式。`SlotLayout` 只提供字段和动作槽。草稿没有执行权 |
| 采集与授权 | [contract.py](../../scripts/procedural_memory/contract.py) 的 Windows `Profile`、[windows_source.py](../../scripts/procedural_memory/windows_source.py)、[trace.py](../../scripts/procedural_memory/trace.py) | 绑定获准进程、版本和窗口。事件用符号和槽号表示。失焦、来源中断或敏感控件触发停止或记录缺口 |
| 学习与审核 | [mining.py](../../scripts/procedural_memory/mining.py)、[catalog.py](../../scripts/procedural_memory/catalog.py)、[ranking.py](../../scripts/procedural_memory/ranking.py)、[release.py](../../scripts/procedural_memory/release.py) | 按来源去重。独立验证与人工审核后才可发布。候选分数不能替代授权，撤回来源使派生版本失效 |
| 执行与确认 | [desktop.py](../../scripts/procedural_memory/desktop.py)、[online.py](../../scripts/procedural_memory/online.py)、[native.py](../../scripts/procedural_memory/native.py)、[effects.py](../../scripts/procedural_memory/effects.py) | 执行、回录分别确认。发送前重查，独立读回后确认。已派发而结果不明时保留未决记录，禁止补发 |

`contract` 继续导出原有类型。`Profile.key`、`Pattern.encode()`、`Pattern.key` 和本地数据库格式不变。轨迹入库与发布继续要求 V1 的已审配置。`Pattern` 中的数字槽位只在对应配置下有效，同一程序指纹不能证明两个配置等价。现有表单词表不要求其他平台也暴露按钮或五个可见状态。

## 下一端接入时的接口约定

下表是设计要求，尚无跨端传输格式。实现可以使用本端原生语言，采用相同的输入样例、拒绝条件和结果判据做一致性测试。

| 交接 | 传递内容与有效期 | 缺失、冲突或过期 |
|---|---|---|
| 业务任务 → 本端绑定 | 任务类型与版本、具名参数及类型、前置条件、动作和核验方法。可参考 [StepSpec](../../scripts/adaptive/contracts.py) 中能力和核验器的分工 | 任一必需参数映射缺失、重复或含义变化，停止自动执行 |
| 本端绑定 → 能力判断 | 平台、分发渠道、应用身份及版本、配置版本、当前对象、会话代次。按任务分别检查观察、保存、执行、核验和生命周期条件 | 缺省拒绝。应用升级、切换对象、撤权或会话中断后重新绑定。授权只允许缩小平台与渠道允许的范围 |
| 采集器 → 学习 | 授权范围内的来源组、会话、分段、单调序号、采集与到达时间（UTC 毫秒）、动作、状态和主体。未知主体保持未知 | 缺口前后不能拼成成功。禁止存入输入原文、账号、截图、原始键流和系统句柄。延迟到达的事件不能覆盖更新的授权状态 |
| 执行器 → 核验器 | 本次任务 ID、对象 ID、动作 ID、绑定代次、发前状态与派发凭据。执行器只报告是否已派发 | 派发前缺核验路径则仅提供指引。派发后中断或回读矛盾则锁定未决，恢复时先对账。旧结果、页面已打开、接口已受理均不足以确认业务完成 |
| 核验器 → 反馈 | 同一任务和对象的新证据、记忆版本、已证成功、失败或未知。显式评价独立计数 | 指引、无评价和缺回执分别统计。其他平台的成功记录不增加本地版本的可信度 |

**授权彼此独立。** 可以只观察而不执行，也可以按用户本次授权执行而不保存学习轨迹。无后台运行保证时，在前台处理已获准的片段，失去有效上下文后结束本段。恢复前先检查过期、删除和未决动作，禁止自动续录或重放。

**跨平台部署与跨设备同步分开。** 当前各库只在本机使用。未来若引入迁移，最多先把去标识的语义模板作为未审核候选。目标端需重新映射、独立试验、审核和授权。未解决来源撤回传播前，不开放用户经验同步。单机账本无法阻止两台设备重复提交。同一业务任务跨设备接力还需服务端幂等与结果查询，缺失时禁止自动接力。

**协议保持兼容。** [Freefall v1](../../protocol/README.md) 的 `session.create.platform` 用于桌面键位选择。`memory.set` 和 `routines.set` 属于会话接口，均不传递持久轨迹或发布权。若未来需要通信，先设计版本协商和拒绝未知能力的样例，再同步协议及各客户端测试。保留默认演练和指引模式禁止派发的约束。

## 四端投放路径

| 平台 | 优先路径 | 上线前必须确认 |
|---|---|---|
| Windows · 本期 | 经典 Win32 单窗，WinEvent 观察，[UI Automation](https://learn.microsoft.com/en-us/windows/win32/winauto/uiauto-uiautomationoverview) 定位与读回，沿用本地执行账本 | 当前仅有受控实验。真人前台、失焦、锁屏和异常退出仍需在获准环境验证 |
| Android · 设计 | 优先应用内事件与自有或合作应用明确支持的 [Intent](https://developer.android.com/guide/components/intents-filters) 或业务接口 | 分渠道核实。面向 Google Play 的通用助手不以无障碍服务自主规划和执行学习所得流程。[Google Play 政策](https://support.google.com/googleplay/android-developer/answer/10964491?hl=en)区分自主操作与静态人工规则 |
| iOS · 设计 | 应用内示教与业务状态查询。通过 [App Intents](https://developer.apple.com/documentation/appintents) 向快捷指令等系统入口提供本应用动作 | 按[沙盒和后台运行边界](https://support.apple.com/guide/security/security-of-runtime-process-sec15bfe098e/web)设计。不能依赖任意第三方应用跟踪、输入注入或常驻进程 |
| 原生鸿蒙 · 设计 | 自有或合作应用内事件和业务查询，评估[意图框架](https://developer.huawei.com/consumer/cn/doc/HarmonyOS-guides/insight-intent-overview/)公开的动作 | 单独核对目标版本、设备和 [Intents Kit 资格](https://developer.huawei.com/consumer/cn/doc/HarmonyOS-Guides/intents-introduction/)。启用扩展后仍需核实[具体操作权限](https://developer.huawei.com/consumer/cn/doc/HarmonyOS-references/errorcode-accessibility/)。不继承 Android 结论 |

## 为什么只先实现 Windows

以同一个预览任务为判据，四端照搬桌面控件录制会依赖无法保证的全局观察与输入权限。四套独立学习系统又会重复维护证据、撤回和失败恢复规则。本期把受限程序和候选定义单独维护，Windows 继续承担采集与执行。新增成本是每端都要核实业务语义和核验器。若下一端仅能打开目标应用，先报告指引覆盖率，保留自动执行缺口。

### 验收与反例

1. **当前 Windows 回归。** [契约测试](../../scripts/test_pm_contract.py)锁定原有指纹、编码和导入方式，验证无窗口信息也能检查槽位，拒绝越界、外部平台字段及不合规配置。按[隔离复现步骤](../../benchmarks/procedural_memory/README.md)复跑离线回归和跨进程采集。现有[验收报告](topic-acceptance.md)的真人验收缺口继续保留。
2. **当前 Windows 性能。** 已存档实验中，动作 P95 从 203.8 增至 250.3 微秒，增幅 22.8%，超过 5% 调查线 17.8 个百分点。保持默认关闭。后续同机配对测量输入延迟、落盘延迟、漏采与撤回，不能以取消持久化换取通过。
3. **下一端启动条件。** 选一个可重置的原生预览任务，先验证两个具名参数顺序相反、缺一项能力、校验失败、发前撤权、发后挂起、旧结果误用与重启重复请求。分别要求正确重绑、零越权、零误报完成、未知不重发。若原子接口没有编辑事件，按业务步骤验证，禁止伪造中间操作。
4. **投放判据。** 每个平台和渠道单列同一批请求。报告全部请求中可自动执行比例、独立核验完成比例、仅指引、拒绝及未决数量。耗时从请求到独立确认按整条任务计算，移动端另测耗电与后台中断率。缺能力的请求保留在总分母内。窗口实验、模拟反馈与真机成绩分列。
