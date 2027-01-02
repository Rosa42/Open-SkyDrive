# 轨迹与程序记忆的跨项目迁移

![组件图。Freefall 宿主核对业务目标和现场情况，模块只返回选技建议。独立授权采集的轨迹先归并，经验证和人工审核后进入私有程序目录。](components.svg)

**用同一份 `skydive_pm` 服务多个 Freefall 分叉。** 复用符号轨迹、草稿归并、审核发布和选技逻辑。各项目保留自己的会话、业务语义、权限、执行器和结果核验。包版本 `0.2.0`，建议接口 `API_VERSION = 1`。

### 迁移时哪些部分要改

| 组件 | 谁维护 | 接入新项目时的工作 |
|---|---|---|
| 轨迹与记忆 | 模块 | 原样安装。每个项目、每位用户独立建库。 |
| 只读调度 | 模块 | 程序和守卫可独立查询。无候选时保留已审核的适用限制。 |
| Freefall 适配 | 模块与宿主 | 用目标分叉自检会话和私有目录。接口变化时只改适配层。 |
| 目标与证据 | 宿主 | 定义业务效果、应用配置和本次现场检查。 |
| 采集与执行 | 分开启用 | 可选用 Windows 单窗采集器。业务动作始终由宿主授权、执行和对账。 |

> 同一任务在 A 项目可能叫“预览路线”，在 B 项目可能叫“试算”。两边都可以绑定 `route.preview`，但要分别审查按钮、校验条件和完成证据。A 的成功记录不能替 B 授权。

## 01 在目标分叉验证兼容性

### 先带走代码

解压 `skydive-pm-0.2.0.zip` 到独立目录。下面在解压根目录运行，使用目标项目的 Python 环境。核心只依赖 Python 3.11+ 标准库，宿主自检另需目标分叉自己的 Freefall 及其运行依赖（含 Pillow）。

```powershell
python -B -S .\check_core.py
$env:PYTHONPATH = "D:\TargetProject\src"
python -B -c "import freefall; print(freefall.__file__)"
python -B .\check_freefall.py
```

将示例路径换成目标项目的 `src`。在临时终端里核对导入路径，避免加载其他分叉。首项自检用合成轨迹验证发布、只读选技和撤回。第二项在临时目录建空库，用真实 `Session` 和合成帧检查会话边界，断言没有发出桌面命令。测试证据仅用于临时库。

### 选择一种部署方式

- **源码随项目维护**　将解压出的 `skydive_pm/` 放入目标项目可导入的源码目录，保留许可证。避免与同名已安装包共存。
- **按版本安装**　在目标项目虚拟环境中安装随附的 wheel。源码 ZIP 也可用于重新构建。自检脚本和组件图保留在 ZIP 内。

```powershell
python -m pip install --no-deps .\skydive_procedural_memory-0.2.0-py3-none-any.whl
```

安装后离开解压目录，再核对 `skydive_pm.__file__`。同一次调用统一使用 `skydive_pm` 的类型。宿主无需替换 `freefall` 包、客户端或通信协议。

### 为目标项目建新库

```powershell
$root = Join-Path $env:LOCALAPPDATA "TargetProject\pm-v1"
python -m skydive_pm --directory $root learn
python -m skydive_pm --directory $root drafts
```

仅对新建的项目专用路径执行初始化。首次可信登记时，用 `Catalog(root / "catalog.sqlite", create=False, read_only=True).identity()` 获取库标识，将其保存在宿主配置中。后续启动只比对已登记标识。库缺失、身份变化或私有目录检查失败时保持关闭，禁止自动接受新库。

## 02 接入一个只读建议入口

宿主先把用户目标解析为已审核的业务效果，再传入现场事实。下面假设已审核的 `profile` 中第 0 个按钮是预览。代码只在宿主明确开启后装配。变更映射时提升 `revision` 并重建实例。

```python
from skydive_pm.advice import API_VERSION, Advisor, Binding
from skydive_pm.freefall_bridge import suggest
from skydive_pm.private import protect, recheck


def connect(root, pinned_id, profile):
    if API_VERSION != 1:
        raise ValueError("incompatible advice API")
    token = protect(root, required=("catalog.sqlite", "reviews.sqlite"))
    binding = Binding("route.preview", profile, button=0, revision=1)
    advisor = Advisor(root, library_id=pinned_id, bindings=(binding,))

    def on_request(session, effect, facts):
        recheck(root, token)
        return suggest(session, advisor, effect, facts, enabled=True)

    return on_request
```

传入 `pathlib.Path` 和通过 `skydive_pm.contract.Profile.load` 读取的本地配置。宿主负责处理初始化与目录检查异常，停止本次建议。每个请求重新构造 `skydive_pm.advice.Facts`，不能照抄上一次的检查结果。

| 现场信息 | 宿主必须核实的事实 |
|---|---|
| `profile_key`、`target_bound` | 真实应用、窗口、业务对象与当前配置及授权范围一致。单凭窗口标题无法确认。 |
| `ledger_clear` | 同一业务效果没有在途或结果不明的回执。未知按未决处理。 |
| `inputs_complete`、`fields_empty` | 本次请求已给齐参数，目标字段仍为空。无需传入字段内容。 |
| `can_verify` | 宿主有能力独立证明本次效果。建议接口本身不执行验证。 |

> 宿主在本次请求边界调用一次。不要在视频逐帧循环里查库。显示前再核对目标、映射版本和现场。若对象改变，丢弃旧建议。`PROPOSE` 只供展示，不能直接转换为桌面命令。

## 03 开关、回退与后续扩展

### 一次请求怎样结束

适配器默认关闭，返回 `HANDOFF / disabled`。开启后先查未决效果，再查 Windows 单窗会话和当前画面。按效果、配置和按钮筛选完整程序。默认只接受等待校验有效的程序，再从中选排名最高者，并复查证据和守卫。首位结果不可靠时要求重验。

| 返回值 | 宿主的处理方式 |
|---|---|
| `RECONCILE` | 先核实上次业务是否已发生。禁止自动重试。 |
| `STOP` | 会话暂停、停止、关闭，或目标、画面、审核证据有问题。停止建议，等新证据。 |
| `ASK` | 参数缺失或映射不唯一。请用户补充或澄清。 |
| `HANDOFF` | 没有适用程序、条件不足或功能关闭。交回宿主，不按原字段顺序自动执行。 |
| `PROPOSE` | 展示技能编号、版本和依据。宿主可用 `catalog_epoch` 和 `binding_revision` 识别旧建议。 |

### 从 0.1.0 升级

`Advice.guard_conditions` 逐条给出守卫编号、版本、触发状态 `when`、等待条件 `wait_for` 和限制 `restriction`。无程序、或程序不符合等待要求时，`HANDOFF` 仍可能附带限制。宿主必须先核对当前对象和限制，尤其不能将 `HANDOFF` 当作执行授权。

字段已填写时，用同样的宿主现场检查和私有目录复核，单独调用 `skydive_pm.freefall_bridge.guard_advice(session, advisor, effect, facts, enabled=True)`。只查询限制，不进行程序排名。命中 `REOBSERVE` 时暂缓调用并重新观察。命中 `STOP` 时停止。状态未知、审核过期、证据消失或对象改变都不能据此放行。没有守卫也不提供权限。默认关闭，既有 API 版本保持 1。

`skydive_pm.focus_memory` 是离线实验模块。它从脱敏的焦点转换记录归纳标签或输入区的优先顺序，按来源分隔，返回不可执行的角色偏好。`freeze` 只生成内存快照。调用方负责事前的来源审核、独立性和撤回重建。`schemas()` 去除本地项，必须在归纳之前剔除目标来源。该入口没有自动挂到 Freefall、正式程序库或真实桌面。当前证据不支持默认开启跨应用焦点偏好。

### 独立启用采集和学习

- **只做学习**　单独安装 Windows 依赖 `pywin32==312`，先用 `python -m skydive_pm.windows_source --help` 核对配置。采集仅限显式授权的前台 Win32 经典表单。`learn` 处理已结束轨迹，`drafts` 查看候选，`publish` 要求匹配的独立试验证据和明确审核。
- **只给建议**　读取本项目已发布的目录和审核证据。无需开启采集或常驻学习器。暂停供帧后必须有新帧，停止前的画面不得复用。
- **回退**　先停用请求入口并清空界面旧建议，再分别停止已启用的采集和学习。保留私有库与未决回执，继续按原宿主流程对账。卸载模块不等于删除历史。

### 平台与交付边界

当前只提供 Windows 适配。Android、iOS 和鸿蒙可沿用符号事件和审核流程的设计，需各自实现应用绑定、授权、观测与效果核验。当前 `Profile` 仍描述 Win32 表单。自然语言解析、多步技能图搜索和自动执行均未随包交付。

源项目可运行 `python packaging/procedural_memory/build_kit.py <新文件.zip>` 重建。构建器只复制指定源文件、许可证、说明和自检，不打包数据库、用户配置或桌面执行器。
