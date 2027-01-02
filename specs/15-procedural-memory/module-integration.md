# T015 在 Freefall 分叉之间复用轨迹与程序记忆

![宿主提供会话、授权和现场事实，调度器查询审核通过的版本并返回只读建议。](../../packaging/procedural_memory/components.svg)

**当前迁移包为 `0.2.0`。** [接入指南](../../packaging/procedural_memory/README.md)增加独立的 `freefall_bridge.guard_advice` 查询。无完整程序时仍可返回等待或停止条件。源码包和 wheel 已分别在 `c0d164d`、`f5e19ab` 的 Freefall 会话代码上通过自检。下文 `0.1.0` 记录保留原版本口径。[首轮纠错与迁移实验](focus-rounds.md)中的焦点偏好只做离线验证，未在宿主自动启用。

**目标项目只需要安装一个 Python 包，提供业务映射和一次请求入口。** 模块默认关闭。宿主在确认本次请求可处理后，调用 `freefall_bridge.suggest`，在界面展示建议或处理拒选原因。原 Freefall 代码、客户端和协议均无需整体迁移。本期未向现有会话自动注册入口。

[接入步骤与可运行示例](../../packaging/procedural_memory/README.md) · [组件图原稿](../../packaging/procedural_memory/components.svg) · [高清图](figures/module-components.png) · [调度方案](scheduling-strategy.md) · [四端规划](platforms.md)

## 为什么把边界设在建议返回处

每个分叉可能具备不同的任务队列、执行授权、核验条件和回执格式。把这些能力一起带走，会要求新项目替换已有的执行链，也容易让两个调度器写入同一个效果。现阶段采用进程内调用，不新增模型、网络服务和客户端消息。在原项目中，显式执行路径与模块共用同一套程序筛选、排序、重验和守卫查询，执行策略分别管理。

| 能力 | 代码入口 | 对接约束 |
|---|---|---|
| 符号事件与草稿 | [trace](../../scripts/procedural_memory/trace.py)、[mining](../../scripts/procedural_memory/mining.py) | 本端将受授权事件转换为受限符号。原始文本和画面无需交给选技模块。 |
| 审核、撤回与排序 | [release](../../scripts/procedural_memory/release.py)、[catalog](../../scripts/procedural_memory/catalog.py)、[ranking](../../scripts/procedural_memory/ranking.py) | 撤回后不能继续使用旧建议。发布、审核和原始轨迹按项目与用户隔离。 |
| 宿主调用 | [advice](../../scripts/procedural_memory/advice.py)、[freefall_bridge](../../scripts/procedural_memory/freefall_bridge.py) | 约定 `API_VERSION = 1`，明确传入效果、配置、绑定修订号和当前事实。建议的版本信息不构成执行凭据。 |
| 共享选技 | [selection](../../scripts/procedural_memory/selection.py)、[原项目执行器](../../scripts/procedural_memory/online.py) | 宿主要求等待校验时，先排除不满足此条件的程序。无合格程序就交还。原项目既有显式执行入口保留自己的后备策略。 |
| 可选平台依赖 | [目录保护](../../scripts/procedural_memory/private.py)、[Windows 采集](../../scripts/procedural_memory/windows_source.py) | 命令行管理和采集需要宿主提供 `freefall.private_dir`。Win32 采集另需 pywin32。移动端按平台适配和重验。 |

### 目标项目的三个接入点

1. **本地登记**　初始化一个新的私有库。用 `from skydive_pm.catalog import Catalog` 读取库标识，在宿主的受保护配置中固定该标识。每次启动校验路径、库身份及 API 版本。原项目的轨迹、审批、投票、执行回执与登录状态均不随包传递。
2. **业务映射**　例如项目 A 有独立的路线预览按钮，项目 B 只有下单按钮。即使两者表单完全相同，B 也必须让 `route.preview` 保持未绑定，返回 `HANDOFF`。将来 B 增加独立预览功能时，再登记新版本映射和新证据。
3. **请求入口**　仅对当前明确请求提供一次建议。宿主校验真实窗口、对象、授权、取帧时效和回执。适配层在建议前后检查模式、窗口范围、帧与会话状态。接口不兼容时保持关闭。若未来要自动执行，还须将映射版本、撤回检查及本次授权纳入宿主发送前的同一次检查。

## 本次发布验证

交付版本为 `skydive_pm 0.1.0`。使用本地两个代码快照的真实 Python 会话和私有目录实现，分别加载解压源码和离线安装的 wheel，核对两种包实际导入路径。两个宿主共用现有的 Python 3.13.13 运行依赖，均使用内存客户端、假后端和合成画面。

| 验证对象 | 结果与范围 |
|---|---|
| Open-SkyDrive 专题分支 `c0d164d` | 两种包均通过临时私有建库、会话范围、暂停恢复、停止与关闭自检。 |
| Freefall 上游 `f5e19ab` | 两种包均通过同组检查。所测会话没有发出 `computer.commands`。 |
| 不加载 Freefall 的核心 | Python 3.12、3.13、3.14 通过合成示教、草稿隔离、模拟审核、只读建议及删除来源后撤回。未实测 3.11。 |
| 原项目与适配回归 | 离线 599 项测试与 42 个子测试通过，含 [13 项建议边界测试](../../scripts/test_pm_advice.py)。另有 10 项协议测试通过。 |
| 产物一致性 | 同一环境重复构建的 ZIP 字节一致。源码包与 wheel 的 15 个 Python 模块逐一比对一致。迁移指南示例另用临时库和模拟会话复核。 |

**尚未验证的范围**　其他业务分叉、真人前台录制、实际业务动作和移动端。只检查了 Windows 采集命令入口。上述数字衡量兼容性和回归，均不能当作真实任务成功率。

### 重建与回退

[构建脚本](../../packaging/procedural_memory/build_kit.py)从 `scripts/procedural_memory` 按名单打包，输出路径需为新文件。解压后按[接入指南](../../packaging/procedural_memory/README.md)依次运行两个自检，在解压根目录用 `python -m pip wheel --no-deps .` 可再构建 wheel。自检失败时保留宿主原有路径。回退时停用建议入口，单独停掉已启用的采集和学习，始终保留未决回执。
