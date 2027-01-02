# Open-SkyDrive 规格驱动开发

所有阶段先写用户行为和拒绝条件，再确定接口与验收测试。先运行失败用例，再实现、回归、填写实测记录，按阶段提交并同步 origin/develop。自动化试验默认只向临时测试窗口派发。真实应用由用户指定并授权，记事本实测需要单独指定 --live-notepad。涉及外部业务写入时独立核对对象及授权。

| 阶段 | 用户要能做到什么 | 退出依据 |
| --- | --- | --- |
| [01 自主操作](01-desktop-loop/spec.md) | 一次指令连续操作当前窗口，验证后推进 | [真实 4B、UIA 和无控件截图在同一任务中完成](01-desktop-loop/acceptance.md) |
| [02 窗口技能](02-skills/spec.md) | 通过预筛选唤起带参数、可验证、版本锁定的操作 | [真实执行、拒选、版本与调用统计](02-skills/acceptance.md) |
| [03 长程规划](03-planning/spec.md) | 分阶段运行、等待证据、进程重启后从检查点继续 | [暂停、恢复、未决对账、跨阶段去重](03-planning/acceptance.md) |
| [04 窗口轨迹学习](04-learning/spec.md) | 授权记录，离线归纳和复核后发布为可复用技能 | [脱敏、合并、审核与重放](04-learning/acceptance.md) |
| [05 端云协同](05-hybrid/spec.md) | 本地可先行，云端并行补充后续规划 | [首段不重放、迟到丢弃、离线降级与权限边界](05-hybrid/acceptance.md) |
| [06 记事本写作](06-notepad/spec.md) | 一句话让本机 4B 写一个小故事并填入新记事本 | [手动复测、自动复测与全文核验](06-notepad/acceptance.md) |
| [07 数据传递](07-dataflow/spec.md) | 一份正文按需交给多个消费者，绑定预览与读回 | [同稿交付、选区与失效实验](07-dataflow/acceptance.md) |
| [08 本机组合](08-planning/spec.md) | 用自然语言组合创作、原文或选区、连续处理与多个交付对象 | [三轮本机 4B 实测与边界](08-planning/acceptance.md) · [正文质量约束](08-planning/content-spec.md) |
| [08a 应用常识](08a-app-knowledge/spec.md) | 按应用和目标查交互知识、补充技能召回、用概念匹配当前控件 | [规划、控件绑定和迁移验证](08a-app-knowledge/acceptance.md) |
| [09 动态执行](09-dynamic/spec.md) | 等待、文件条件、原稿恢复和局部改派 | [中断点、核验回执及独立验收](09-dynamic/acceptance.md) |
| [10 端云并行](10-parallel/spec.md) | 已授权首步、迟到回包、本机退化和前台互斥 | [成对对比与独立验收](10-parallel/acceptance.md) |
| [11 组合配方复用](11-recipes/spec.md) | 记录、去重、审核、重绑与本地回放 | [新窗口及新文件验收](11-recipes/acceptance.md) |
| [12 工单试点](12-pilot/spec.md) | 工单、编码工具、Git、CI、草稿与对账 | [CLI 试点与真实只读核验](12-pilot/acceptance.md) |
| [15 程序记忆 · 第一期](15-procedural-memory/spec.md) | 复用 02 的调用记录和 04 的草稿，在审核与确认时显示提示。独立程序库另行授权 | [离线验证及未接入范围](15-procedural-memory/acceptance.md) |

阶段间的责任分配、实现与证据见[当前系统详细设计](../docs/system-engineering-design.md)和[需求追溯表](../docs/system-engineering-trace.csv)。设计来源见[系统工程方案](../docs/system-engineering-redesign.md)与[组合任务计划](../docs/composable-task-plan.md)。各阶段的证据仅覆盖已验证应用和路径。

### 程序记忆专题分支

- [V1 受控表单与独立调度实验](15-procedural-memory/topic-spec.md) · [T015 任务与验收](15-procedural-memory/TASKS.md) · [隔离验收与未验边界](15-procedural-memory/topic-acceptance.md) · [使用指南](../docs/procedural-memory-v1.md) · FR-151 至 FR-156。依赖 01、04，与 11、13 兼容。
  - [四端设计与 Windows 实施范围](15-procedural-memory/platforms.md) · 当前只实现 Windows。Android、iOS 和原生鸿蒙待各端单独验证。
