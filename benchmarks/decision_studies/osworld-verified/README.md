# OSWorld-Verified 单任务适配器

[逐步重规划与输入前验证](VISIBLE_RESULTS.md)的两项 Lite 任务仍为 0/2。9 次有后续观测的文字预测都未确认。[输入区域对照](FIELD.md)中，离线表单填对数从 2/4 变成 4/4，仅 2/4 写对后立即停止。此处各项实验均不代表正式 360 题成绩。

[初次 Lite 实测](LITE.md)、[变化反馈对照](CONTRAST_RESULTS.md)、[本机 Qwen 与视觉模型分工](ROUTE_RESULTS.md)和[循环恢复](RECOVERY_RESULTS.md)的完整轮均为 0/2。两次缺少终态的规划轮另列。恢复组在实际来宾里确认一次画面交替且点击位置重复，换用导航键后仍未得分。[局部状态补读](../osworld-perception/STATE.md)目前只有合成证据。以下正式版适配器的测试仍限于协议层面。

目标是让本机策略在受信评测进程已创建的专用 Ubuntu 来宾中，按截图单步操作，由固定版上游评分器判定终态。代码不创建、下载或启动虚拟机。这里只验证协议和失败边界。成绩必须在真实环境中另行测量。

在专用虚拟机上接通前，先核对[快照复位和关机回执](VM_RESET.md)。受信调用方可注入独立命令执行器，等待复位结束再配置任务。单题结束若清理未确认，不计入已核实成绩。该接口目前用模拟执行器验证，未提供自动下载或接管现有 VMware 实例的入口。

## 接口与约定

* 受信方用[已核对任务版本](../osworld-perception/check_cards.py)的原始 JSON 调用 `verified_adapter.episode(env, config, decide)`。逐题新建无跨题缓存的策略，独占一个 [DesktopEnv](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/desktop_env.py#L82-L197)，指定 `computer_13`、`Ubuntu`、1920×1080，关闭辅助树和终端观察，不挂载主机文件。受信启动器须在构造环境之前清除子进程的 `OSWORLD_VM_SECRET_MOUNTS`。上游即使显式传空列表，仍会合并这个环境变量。
* 按[固定版单题循环](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/lib_run_single.py#L14-L71)，重置后等 60 秒再取首帧，结束后等 20 秒再评估一次。每轮只允许一个原子动作，最多 30 步，包含等待和显式结束。计满后不追加结束动作。上游循环允许一次决策带多条动作，此处按一条决策对应一次 `env.step` 收紧。单步间隔沿用上游启动器默认的 0 秒。
* `decide(instruction, png, history)` 仅收到公开指令、无附带元数据的截图字节、本题最后五步确认后的动作副本。不得传任务号、配置、路径、日志对象、控制器、来宾地址、辅助树、终端、评分或答案。回调是经过审查的本机策略或 IPC 客户端。接口隔离不能阻止同进程恶意代码检查栈，运行不受信代码时需要另设隔离工作进程。
* 动作使用 `action` 字段。`click`、`double_click`、`right_click` 带原始像素整数 `x` 和 `y`。`key` 带允许的 `keys` 列表，`type` 带短可打印 ASCII `text`，`scroll` 带非零整数 `dy`。`wait`、`done` 和 `infeasible` 无参数。拒绝脚本、命令、启动终端的快捷键、不完整或多条动作。原始候选不得用字符串插入来宾命令。仅由上游将已校验动作转为来宾输入。受信启动器仍须保证隔离环境与策略禁止使用终端，限制共享剪贴板和外部副作用。鼠标本身不能保证目标窗口安全。
* 只有策略明确判断要求无法实现才能选择 `infeasible`，由上游接收 `FAIL`。普通完成或放弃选择 `done`。异常、超时、缺帧和提交后缺回执一律不转为 `FAIL`。上游 [step 和 evaluate](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/desktop_env.py#L456-L557)的即时奖励固定为零，不作为终态。
* 上游 [controller](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/controllers/python.py#L234-L273) 在未能确认送达时可能返回空结果，step 不向外转发。只在单步期间核对底层指令的唯一回执及[来宾返回码](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/server/main.py#L72-L111)，随后恢复方法。回执仅证明来宾执行过程返回，不证明目标成功。无回执时停止，不重发。
* 异常记录固定类别，无任务原文、输入内容或异常正文。上层负责限时、进程隔离、专属镜像和快照核验、真实录像、环境关闭和结果落盘。硬超时必须停止该会话并保留未完成项。仅在清理成功后承认本次结果。汇总按原计划保留未开始任务，全员完成时才有完整均分和严格成功率。

## 验收

用合成环境模拟已知的上游调用顺序。覆盖截断历史、图像元数据、终态与中间奖励区分、显式不可行、异常中止、参数范围、伪造回执、重复派发、超出预算、计划缺项和分母。测试不得启动 DesktopEnv、调用模型或发送真实输入。

执行记录为 2026-12-31 在 Windows 上以 Python 3.13 运行。新增失败测试先因缺少模块而停止，第一版通过 53 项。补充 8 项测试后发现一处可复现的问题。策略在来宾派发期间修改原选择对象会污染历史，复测为 1 项失败、60 项通过。改为发送前保存动作副本、确认后才写入历史。最终 61 项通过，Ruff 通过。未实测 VMware、评分器、模型或真实回执。

~~~powershell
$env:PYTEST_DISABLE_PLUGIN_AUTOLOAD = "1"
& .venv/Scripts/python.exe -B -m pytest -q -o addopts= -p no:cacheprovider --tb=short benchmarks/decision_studies/osworld-verified
~~~

## 在受信脚本中使用

将本目录加到调用进程的模块搜索路径。受信编排器持有配置、环境与结果。示例只展示函数边界，调用方提供实际实例和策略。

~~~python
from verified_adapter import aggregate, episode

def collect(env, trusted_config, policy):
    return episode(env, trusted_config, policy)

def report(frozen_ids, committed_rows):
    return aggregate(frozen_ids, committed_rows)
~~~

`episode` 返回任务编号、`status`、`reward`、`steps`、`truncated`。仅 `scored` 含有效分数。`environment_error` 表示初始化或首帧失败，`policy_timeout` 表示策略抛出 TimeoutError，`policy_error` 表示其他策略错误，`unknown` 表示派发或后续观测不确定，`evaluator_error` 表示评分异常。阻塞回调必须由外层看门狗限时。异常后不对同一来宾继续操作，外层须独立核实快照恢复。聚合器不读取配置内容，调用方负责使用已冻结的清单。`complete_mean` 和 `strict_success_rate` 采用 0–1 标度，`mean_steps` 计入所有等待和终止，三者只有全部计划任务都成功取得终态分时才可用。
