# 12 工单到草稿试点

目标是把已有 RepairJournal 接到经过登记的 Git 工作区、编码工具、测试和托管平台。只允许处理用户指定的仓库、工单版本、分支、目标、会话、轮次和测试套件。文字与截图都不是完成回执。合并、自动推送工作分支、自动发布工单或留言均不在范围内。

1. P12.1 从平台读取未关闭工单，校验仓库、单号和版本。对预先分配的干净工作树登记基线。只有新发出的 start_agent 意图可启动编码工具。轮次完成需另验 Git 后继提交和非空差异。
2. P12.2 接入指定 GitHub Actions 工作流或明确选取的本机测试套件。校验套件、提交和构建序号。批准只对当前版本有效。写入前复核工单、提交、来源分支、目标基线、CI 批次、平台查询。失败、未知或失配不得创建 PR。平台已存在同源 PR 时不得重复创建。
3. P12.3 仅显式授权时可创建草稿。一次性领取意图，超时重启只查不重发。创建 ACK 不能完成。平台独立读回仍然打开的同仓草稿、分支、提交、工单、任务标记和已知编号后才算完成。对试点前已经存在的历史 PR 单设只读复核路径，限定预先指定 PR 号、原始提交和工单关联，不允许用其代替新任务的凭证。
4. P12.4 临时 Git 仓和模拟平台先测重复、断网、乱序、旧批准，再用自有公开仓库既有工单和草稿只读验证。真实平台没有 CI 时如实报告，只读复核可单独执行可信历史版本的本机回归，不冒充远端 CI。

测试接口在 freefall.tasks.repair_pilot。Pilot(journal, scope, checkout, forge) 使用已 start 的 Scope，issue 为纯数字字符串。forge.issue(scope) 返回 Ticket(repo, issue, revision, title, body, open=True)，forge.refs(scope) 返回 (branch_sha,target_sha)，forge.ci(scope,head) 返回 Build(suite,head,id,sequence,status)，status 为 started/pass/fail。forge.find(scope) 返回同源 PR 列表，forge.create(scope,head,marker) 返回编号字符串，需单独查询确认。Draft(number,repo,branch,target,head,marker,open=True,draft=True)。marker(scope,state) 为稳定标记。Pilot.start(agent) 调用一次 agent(scope,ticket,checkout)；Pilot.finish(session,turn) 绑定轮次推进 Git 核验；Pilot.poll() 更新 CI；Pilot.approve(version,*,approved=False) 复核版本；Pilot.sync(*,allow_create=False) 一次对账，创建后下次 sync 才能完成。方法返回当前 State，拒绝可抛 Unconfirmed。真实平台写入默认关闭。
