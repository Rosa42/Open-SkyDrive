# T015 非参数化程序记忆 V1

## 轨迹可信度 P0

[计划与判据](p0-trace-integrity.md) · [逐例清单](p0-cases.csv) · [实施记录](p0-results.md) · [既有现场证据](trace-archive-check.md)

- [x] 核对旧档，资源空闲时执行 D0，保留诊断结果。
- [x] 补齐尝试记录与未决动作对账，通过离线故障注入。中断与未决目录拒绝重放，人工复核后另开批次。
- [x] 题外诊断单次保存。诊断 07 中 VS Code 目标文件写入、同名对照保持原样，已独立复算。
- [ ] 在单独的来宾快照执行 G01–G05。诊断 08 全屏重绘后，原生计数和标题正确，三次均读回原色，保持未决。
- [ ] 在隔离应用按正式清单执行 A01–A03。单次诊断不能抵扣三次正常保存、同名切换和读回阻断。
- [ ] 独立复算整批结果，按应用、动作和效果判据决定 P1 准入。

## V1 后续 · 四端设计与 Windows 实施范围

以 `9459de4` 为基线，保留以下十项历史验收。新增[平台设计](platforms.md)，本期只实现 Windows。抽出 `symbols.py` 的受限表单词表，`contract.Profile` 继续校验 Windows 配置。未修改持久化格式、设备权限、默认入口或客户端协议。

新增三项契约测试。首次因缺少 `symbols` 失败，拆分后定向 6 项通过。Python 3.13.13 运行[隔离回归与跨进程采集](../../benchmarks/procedural_memory/README.md)，586 项测试、42 项子测试通过。三个非显示窗口的 17 条事件、候选数量、零自动发布和撤回结果与原报告一致。[离屏改选示例](../../docs/procedural-memory-v1.md)复测通过。未运行真人前台 UIA、移动端或全量性能对照。

## 执行原则

[规格](topic-spec.md)及[方案](INCREMENTAL_DEV_PLAN.md)和[冻结接口](contract.md)为依据。A1 后 A2/A3/A4 可并行，B 依赖 A，C 依赖 B。各期先红后绿，逐项 300 秒内，使用 Python 3.12 或项目 3.13 UTF-8 环境和临时目录。定向命令为 python -X utf8 -m pytest scripts/test_pm_对应模块.py。预算按方案第 3 节。* 文件由编排者串行更新。表中 Python 路径相对 scripts/procedural_memory，测试相对 scripts，实验相对 benchmarks/procedural_memory。☐ 待执行，☑ 已验收。用户批准自主推进、本地提交，限制测试资源，按更新后的目标分阶段推送至 origin/feat/procedural-memory-v1，保留主分支不动。

## 任务拆解总览

| 编号 | 模块 | 涉及文件 | 状态 |
|---|---|---|---|
| T015-A1 | 共享类型 | contract.py *、test_pm_contract.py | ☑ |
| T015-A2 | 独立采集与学习 | trace.py、mining.py、test_pm_trace.py、test_pm_mining.py | ☑ |
| T015-A3 | 经验库和动态评分 | catalog.py、ranking.py、test_pm_catalog.py、test_pm_ranking.py | ☑ |
| T015-A4 | 独立原生观察 | windows_source.py、test_pm_windows.py、native_observation.py | ☑ |
| T015-B1 | 发布与登记 | release.py、effects.py、catalog.py *、test_pm_release.py、test_pm_effects.py | ☑ |
| T015-B2 | 计划与执行 | online.py、screen_control/{loop,core,worker}.py *、test_pm_online.py | ☑ |
| T015-B3 | 真实接入与管理 | __main__.py、native.py、desktop.py、private.py、test_pm_private.py、test_pm_cli.py、test_pm_native.py、test_pm_desktop.py | ☑ |
| T015-C1 | 配对留出 | owned_form.py、paired.py、transfer.py、worker_boundary.py、faults.py、test_pm_owned.py、test_pm_paired.py、test_pm_transfer.py、test_pm_faults.py、配对结果 | ☑ |
| T015-C2 | 自演进和性能 | evolution.py、feedback_sensitivity.py、test_pm_evolution.py、test_pm_sensitivity.py、演进结果与计时 | ☑ |
| T015-C3 | 审查与交付 | spec.md、TASKS.md、acceptance.md、specs/README.md *、capture_cost.py、capture_boundary.py、semantic_probe.py、offline_tests.py、check_layers.py、test_pm_capture_cost.py、test_pm_semantic_probe.py、使用说明 | ☑ |

## 详细验收与执行记录

### T015-A1 共享类型

严格 Profile、Pattern、Draft 与指纹，拒绝越界、坏枚举和非公开配置。

AC 落点为 AC-151，scripts/test_pm_contract.py。

执行记录：scripts/test_pm_contract.py 先因无包收集失败，加入冻结公共类型后 2 passed。断言覆盖枚举、序号、重名、拒绝秘密字段与序列化。下文测试解释器实际为主树只读 .venv 的 Python 3.13.13，另用系统 3.12 验证可移植部分。

### T015-A2 独立采集与学习

记录与归并按 contract.md 实现。验证授权、隐私、重复、过期、缺口、日常自动切分、纠错拆解、恢复及来源去重。

AC 落点为 AC-151、AC-152，scripts/test_pm_trace.py、scripts/test_pm_mining.py。

执行记录：定向 pytest trace、mining 先报缺模块，后 25 passed。补误合并、时间及容量反例先出现 5 例、4 例和存储故障失败，修复重放与来源、满库复用、纠错边界、撤销轮询后 41 passed。

### T015-A3 经验库和动态评分

按 contract.md 实现版本、撤销与回滚、解释、反馈和统计全字段。未知不记成功、无评价为 None，独立样本与使用分开。

AC 落点为 AC-153，scripts/test_pm_catalog.py、scripts/test_pm_ranking.py。

执行记录：定向 pytest catalog、ranking 先为收集错误。删除测试先失败 2 例，修复后暴露墓碑属性访问，改为物理删除与墓碑并存。独立探针发现改评重写过去以及新版本无预览机会，先红后增加时点评价表和只读轮转冷门候选。18 passed。

### T015-A4 独立原生观察

按 contract.md 实现独立命令行原生事件源，聚合编辑、调用与状态，过期、失焦、遮蔽、密码及暂停拒绝。原生与替身分列。

AC 落点为 AC-151，scripts/test_pm_windows.py。

执行记录：定向 pytest windows 先缺模块，修复 stat/fstat 时间、静态文字透传、禁用控件、乱序和撤回后 23 passed。native_observation.py 30 会话 180 事件，50 次 WM_COMMAND 应用主动通知、30 次密码拒绝。早期 BM_CLICK 触发前台事件，放弃该方式。无实际交互桌面验收。

### T015-B1 发布与登记

审查绑定、删除与重启、原子防重复和未决对账。

AC 落点为 AC-152、AC-154，scripts/test_pm_release.py。

执行记录：release、effects 先缺模块，逐项覆盖版本、原子撤回、掉电后重启和对账。过期单项清理先缺 forget，补目录事务和失效测试。增加发前只读审批期限复核，先导入失败，后 release 21 passed、effects 3 passed，catalog 14 passed。外部验证报告仍依赖受信审核人核对事实。

### T015-B2 计划与执行

使用现有受保护链，逐步重验，效果登记，独立核验。未命中仍查规则。

AC 落点为 AC-154，scripts/test_pm_online.py。

执行记录：首轮导入失败→12 绿。追加跨进程序列化、状态漂移、共享 Journal 过早确认、发前停止、审核凭据及失效后保留等反例。独立审查提出的 6 项 P1 与 1 项 P2 已按风险加测整改。B1/B2 及原回归 283 passed，18 个子测试通过。另测单目录超过 20 个同作用域同类候选须先明确下线旧项，绝不在运行时任意截断。

### T015-B3 真实接入与管理

独立管理、后台任务、正式命令入口、可复核跨进程原生读回与无模型守卫。

AC 落点为 AC-151、AC-153、AC-154，scripts/test_pm_cli.py、scripts/test_pm_native.py。

执行记录：管理命令首轮导入失败，后台控制和批准 19 绿。视图缺 flags 和运行身份漂移先红，新增粗粒度时钟、终态复核反例后通过。交互入口先缺模块，权限警告、联接、链接和误参数先红，修复三入口存储保护后 3.12 和 3.13 各 107 passed（含 windows、cli）。独立守护进程暂停、恢复、删除使用隔离临时库。受限前台 UIA 未实测。

### T015-C1 配对留出

固定初态，四组各≥24，00合规集合被11包含且新增两个不同未见变体，01单独报误拦。

AC 落点为 AC-155，scripts/test_pm_paired.py。

执行记录：导入失败、窗口 oracle 对调未拒绝、留出污染、字段依赖与聚合审计均曾先红，修复后最终种子 904627 正式留出 4×48 和双目标 4×30。另设 372913 的新三段表单组合且后段依赖前段已核验字段，4×24。三组完整记忆各完成 48、30、24，无回退。实测 38 个故障、7 个真实 IPC 工况，见 acceptance.md。阶段顺序由试验客户端给定。

### T015-C2 自演进和性能

至少1000次，三策略同前缀，动态收益提升。记录100/1000/10000条的延迟和偏差。

AC 落点为 AC-156，scripts/test_pm_evolution.py。

执行记录：先红为无 evolution 和 feedback_sensitivity，后 Python 3.12 与 3.13 分别各 5+5 绿。60 日×4 种子，各 1440 事件，共 4763 次模拟显式评价实际写入。独立重放复算动态 4986/5760，对照静态 3560、反序 3567、频次 3859。补自选自更新重放、偏好、未知回执缺失和切换首日反例。原始数据和开销见 results/evolution.json 与 feedback_sensitivity.json。

### T015-C3 审查与交付

回归清单、独立复核、证据和边界。L0–L2 逐层审计。

AC 落点为 AC-157，本专题 acceptance.md 的手工复核与命令。

执行记录：[验收报告](topic-acceptance.md)列出独立审查、修复和未验条件。3.13.13 离线 583 passed、42 个子测试通过，23 项评测器测试通过。原请求字节一致。L1 合成和 Arena 实跑两次复核一致。L0 仅旧预测重判，L2 仅清单，真人与真实交互桌面 UIA 待验。确认复现步骤和离屏切换示例可运行。补跨进程采集脚本从缺模块到三个真实窗口宿主，17 条事件与预期逐项相符，管理 CLI 完成提案和撤回。
