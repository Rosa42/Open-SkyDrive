# 程序记忆 · 主干系统回归与一期验收

```mermaid
flowchart TD
    S[Windows 主干工作树] --> T[system_tests]
    T --> W[药丸、原控制器、独立程序库及相邻模块]
    W --> A[归档复算、可移植包、OSWorld 适配器]
    A --> R[分组报告离线结果]
    S -->|另行运行且资源空闲| P[P0 真实来宾]
    P --> D[指定诊断只留证]
    P --> F{正式 12 回合全部符合预期}
    F -->|否| H[保留未决，P1 关闭]
    F -->|是| N[仅评估等价场景采集资格]
```

## 主干系统测试

在 Windows 项目根目录运行。使用 Python 3.13、项目及 `dev` 依赖、NumPy、OpenCV 和 Windows 桌面依赖。验证环境使用 `pytest 9.2.0`、`numpy 2.5.5` 与 `opencv-python-headless 5.1.0.95`。OpenCV 供视觉适配器测试使用。无需另一份研究分支、用户技能库、真实桌面输入、模型服务、云端凭据或虚拟机。

```powershell
python -B -X utf8 -m benchmarks.procedural_memory.system_tests
```

[统一入口](../../benchmarks/procedural_memory/system_tests.py)分两组执行。第一组复用带审计钩子的 [Windows 离线回归](../../benchmarks/procedural_memory/offline_tests.py)，涵盖看屏、Adaptive、内容组合和程序记忆。第二组显式收集 `benchmarks/procedural_memory` 和 `benchmarks/decision_studies/osworld-verified` 的测试，包含临时打包子进程、模拟派发、真实回执复核及受限网络配置检查。测试失败、跳过或预定文件未收集都会返回非零状态。常规 `pytest` 的默认目录仍是 `tests/`。

**2027-01-02 隔离合并验证。** 以 `develop@04d1baa` 为基线，第一组通过 766 项和 73 个子测试，第二组通过 514 项和 63 个子测试，均无跳过。另用本机固定版本的上游目录复核任务清单，确认 360 道任务和 4 道试点的绑定。这里统计的是离线测试与清单核对，没有运行这 360 道任务。

**应用范围。** 现有药丸的查重和历史提示维持原开关。主干可对独立调度、选择性沉淀、调用统计及未决动作进行系统测试。独立执行试验仍需明确授权，录制另行选择。记忆适配器只能为原动作附加核验条件，丢失条件或更改动作即拒绝派发。

**现场边界。** [P0 实施记录](p0-results.md)中的保存效果只在一次诊断中核验，GTK 仍未取得目标色。P1 关闭。真实测试可把 `--runtime` 指向当前工作树根目录，另备固定上游、独占实验环境、QEMU 和镜像。系统回归不会启动上述环境，也不产生模型同题复跑或迁移分数。

## 首期产品基线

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

首期验收没有在真人前台录制或操作，没有运行模型、OSWorld 或 Arena。后续独立执行路径保留主干的现场证据、未决写入和结果核验。[R22–R24 验收安排](spec.md#pm-evaluation)分别跟踪真实窗口、同题复跑和未见任务迁移。
