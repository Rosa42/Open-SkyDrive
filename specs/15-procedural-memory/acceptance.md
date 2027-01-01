# 程序记忆第一期 · 合入验收

[首期实现 2a4ac75](https://github.com/Rosa42/Open-SkyDrive/commit/2a4ac75ada47ad157bdeaa2810020e9686e3f8ba) 基于 `develop@88c7cce`。从 `feat/procedural-memory-v1@c0d164d` 及其工作树选取符号库、独立管理、显式单窗采集、选技与守卫建议。药丸接入见[使用路径](../../docs/project-map.md)和[能力边界](spec.md)。

## 药丸能看到什么

| 操作 | 效果与拒绝条件 |
|---|---|
| 打开本机轨迹草稿的审核对话框 | 当前应用已有相同模板时提示名称与版本。多个匹配只提示数量类别。别名不重复计。动作顺序、控件或期望结果不同就不提示。窗口关闭或身份发生变化时不继续审核。 |
| 选择单个技能并预览 | 按应用、名称和锁定版本读最近 16 次调用，包括该技能在流程中登记的调用。区分已核验、失败、未知、取消和未结束。未知或未结束时提示先检查是否已经生效。去掉取消和未结束后，样本至少 6 次且至少一半未知时建议重新核验。此提示不决定本次执行。 |
| 取消或确认 | 在确认框取消时尚未登记调用，既不派发，也不新增一条「取消」。历史中的「取消」是已登记调用的状态。确认后沿用现有参数、本机权限、直接证据开关、执行器和读回。没有新增模型请求、截图、自动录制、自动发布或后台服务。 |
| 提示库忙、不可读或关闭提示 | 省略提示。原有技能库和轨迹库仍需满足各自既有的运行条件。 |

## 独立程序库的最小使用路径

以下命令适用于有项目 Python 依赖的 Windows 终端。查看帮助不打开窗口。库命令会保护私有目录、初始化所需数据库，请只指定该用途的独立目录。提示功能无需创建这个库。

```powershell
$env:PYTHONPATH = 'scripts;src'
python -B -m procedural_memory --help
python -B -m procedural_memory.windows_source --help
$memory = Join-Path $env:LOCALAPPDATA 'OpenSkyDrive\ProceduralV1'
python -B -m procedural_memory --directory $memory sessions
```

- **录制。** 仅用于已确认应用版本、控件及公开状态标签的单个前台原生表单。[Profile](../../scripts/procedural_memory/contract.py) 约束目标、字段、按钮和状态。版本由 [image_version](../../scripts/procedural_memory/windows_source.py) 确定。须在交互终端指定 `--profile`、`--hwnd`、`--mode`、`--directory` 和 `--consent`。不全局记录。P 暂停，R 对同一窗口重新授权，Q 结束。无通知或身份不确定时保留缺口。
- **归纳与保留。** 用同一目录的 `learn` 执行维护和整理，`drafts` 查看候选。7 天期限只针对独立库原始来源，清理需运行维护。`daemon` 要单独启动。发布或重新验证时显式授权 `--retain` 可让抽象在原始来源过期后保留。主动删除来源仍会撤回关联版本。
- **发布与撤回。** `publish` 需要候选编号、对应配置、独立 [Proof](../../scripts/procedural_memory/release.py) 和 `--approve`。证明包含前态、动作、后态与效果数，覆盖干预和不动作对照。测试样本不能作为真实应用的证据。`revoke` 可撤回版本，`delete` 撤回来源并删除关联会话，均需明确确认。没有新的自动执行命令。
- **查询。** 宿主核对私有目录、库身份和现场事实后，可调用 `Advisor.suggest` 或 `Advisor.guard_advice`。即使返回 `HANDOFF` 也须检查 `guard_conditions`。命中 `REOBSERVE` 时先重新观察，命中 `STOP` 时停止并交由宿主处理。宿主没有可验证的当前证据时不得推定授权。原技能库不自动导入，历史评分也不等于业务权限。

## 已验证的范围

| [追溯项](../../docs/system-engineering-trace.csv) | 复核位置 | 证据及局限 |
| --- | --- | --- |
| R19 · 草稿查重 | [药丸回调测试](../../scripts/test_pm_pill.py) | 临时技能库覆盖跨应用、别名、顺序、预期变化、旧版本、多项命中和窗口失效。模拟用户取消，未写入技能库。 |
| R20 · 版本结果 | [药丸回调测试](../../scripts/test_pm_pill.py) | 分开测试五种状态、跨版本隔离、最近 16 条、锁库和关闭提示。模拟控制器检查确认后仅调用一次，保留本次参数与直接证据开关。 |
| R21 · 独立守卫 | [建议测试](../../scripts/test_pm_advice.py)与[守卫测试](../../scripts/test_pm_guard_advice.py) | 使用临时库检验无可用程序时仍可给出守卫，以及撤回、失效、现场缺证和会话变化。未连接药丸执行器。 |

## 回归与未验项

在项目根目录的 Windows 开发环境中安装项目依赖和 pytest 后运行。测试使用临时库与模拟界面，阻止外部进程启动和非测试回环连接。`offline_tests` 可附加一个尚不存在的 JSON 输出路径。

```powershell
$env:PYTHONPATH = 'scripts;src'
python -B -m benchmarks.procedural_memory.offline_tests
```

首期实现的离线回归使用 Python 3.13.13、pytest 9.2.0，30 个文件共 **530 项测试、73 个子测试通过**。其中 8 项直接覆盖[药丸回调](../../scripts/test_pm_pill.py)，使用真实临时 SQLite 技能库，模拟对话框、窗口标识和控制器。确认路径断言只交给原控制器一次，且直接证据开关继续传递。另覆盖程序库撤回、权限、候选、守卫、桌面执行、Adaptive 与内容组合的离线回归。

没有在真人前台录制或操作，没有运行模型、OSWorld 或 Arena。本期不发布跑分。原专题执行器与 develop 单窗控制器存在冲突，完整派发需另验新鲜观测时间、直接证据、未决写入和独立核验。[R22–R24 验收安排](spec.md#pm-evaluation)分别跟踪真实窗口、同题复跑和未见任务迁移。
