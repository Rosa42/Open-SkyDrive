# 12 受控工单试点

入口是 [repair_task.py](../../scripts/repair_task.py)，独立于桌面药丸。适合有权将目标项目和工单交给 Codex、并能在 GitHub.com 的同一仓库运行 push 工作流的开发环境。只是下载公开代码到工作机，无需登录或执行这些在线操作。平台适配参照 [GitHub PR 接口](https://docs.github.com/en/rest/pulls/pulls)和[工作流运行接口](https://docs.github.com/en/rest/actions/workflow-runs)。

## 离线复测

在项目根目录执行 `.venv\Scripts\python.exe scripts\check_long_tasks.py --repair`。测试创建临时仓库、临时 SQLite 和模拟平台，不执行用户项目中的工单指令。独立 Agent 的 30 项验收通过，涵盖创建后掉线、回执乱序、竞争、错误编号、过期批准、类型错误。发现并修复最后一次平台查询期间工作树变化仍可写入、整数标识错误接受布尔值和浮点数。另用 CLI 模拟编码工具和 GitHub HTTP 返回，验证重开账本、真实本地提交、一次创建和单独读回。阶段 12 合并后的扩展回归共 564 项通过、150 个子测试通过，Windows 跳过 4 个 Bash 用例。

## 真实仓库只读核验

在有完整历史且可使用 gh 的本仓库执行 `.venv\Scripts\python.exe scripts\smoke_repair_pilot.py --read-existing`。使用临时 Git 工作树，从固定基线 74376a0 快进至已有修复 a8277fb。读取[工单 #1](https://github.com/Rosa42/Open-SkyDrive/issues/1)和[草稿 #4](https://github.com/Rosa42/Open-SkyDrive/pull/4)，核对工单版本、关联、仓库、分支、提交、草稿号与状态。历史提交里的 18 项本机回归通过。查询时该提交 GitHub 检查记录为 0，未验证真实远端 CI。若工单被修改、分支移动、草稿关闭或浅克隆没有该提交，复测应停止。

本用例回放已有提交，没有调用真实编码模型。历史草稿缺少新任务标记，所以另报 EXISTING_DRAFT_VERIFIED，新工作流停在 REVIEW。没有发布新 PR、推送修复分支或合并。公开写入路径和真实 Codex 子进程仍需在获准试验环境联调。

## 在自己的获准试验仓执行新任务

1. 配置 Git、gh 和 codex 命令。准备独立干净工作树，origin 必须对应工单仓库，当前分支为专用修复分支，起点应与远端目标分支一致。选择在该源分支 push 时运行的可信工作流数字 ID。试点只支持同仓分支。先审查代码、工作树配置与工具权限。
2. 替换示例中的项目、路径、单号、运行名和工作流 ID。账本默认在用户目录下的 .open-skydrive/repair.db，保留同一份账本以支持跨进程对账。

   ~~~powershell
   $python = ".\.venv\Scripts\python.exe"
   $common = @("--worktree", "D:\Lab\fix-7", "--run", "pilot-7-01")
   & $python scripts\repair_task.py register @common --repo example/project --issue 7 --branch fix/7 --target main --workflow 12345
   & $python scripts\repair_task.py status @common
   ~~~

3. 阅读输出中的范围。仅获准交给 Codex 时，执行 `& $python scripts\repair_task.py agent @common --confirm 本轮确认码`。确认码绑定操作、任务和当前状态，用于防止误用旧批准。它不提供访问控制。每次调用只允许一个新领取的意图启动进程。工单内容通过 stdin 作为数据交给编码工具。失败或退出状态不明时保持 WAIT_AGENT，不自动重新派发。
4. 审核工具留下的改动，在修复工作树中手工提交并按组织规定推送该分支。执行 `& $python scripts\repair_task.py poll @common`。只接收已登记的 push 工作流和对应源分支、提交的最新批次。CI 失败或查不到有效结果时不会获得创建权限。修复提交变化或目标基线移动需要重新评估。
5. 在 REVIEW 核对提交、测试套件和构建号。获批后调用 `approve @common --confirm 本轮确认码`，再用 `sync @common` 只读查询。仅当确实授权对外创建草稿时，用新显示的确认码调用 `create @common --confirm 新确认码`。这些子命令均接在 `& $python scripts\repair_task.py` 后。创建的草稿包含工单关联、提交和任务标记。
6. 再用 `sync @common` 读回。只有 DONE 表示新草稿通过核验。RECONCILE 时只查不再创建，INSPECT 需人工处理。用 `cancel @common` 取消后不会回滚已有修改或中止正在运行的子进程。外部查询与创建无法原子化。并发漂移时保留未知状态，核对平台再处理。不要删除账本后重试创建。
