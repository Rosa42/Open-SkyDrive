# Open-SkyDrive 项目约定

## 系统设计原则

在要求某个子系统变得更强之前，首先审查能否通过总体设计、功能重新分配、运行条件调整以及其他子系统协同，以更低的综合成本满足相同的系统级要求。

评审具体方案时可参考[系统总体设计与方案权衡](skills/system-trade-study/SKILL.md)。

### 轨迹收集与程序记忆

**用尽可能少的程序记忆，最大程度地提高模型一次完成任务的概率。** 优先沉淀模型能做、但首次尝试容易出错的环节。

- **按需沉淀。** 从成功和失败轨迹中提取经核验的关键步骤、易错条件和纠正方法。局部提示或守卫足够时，优先保留它们。模型已能稳定、低成本完成的任务，通常只留必要统计。完整程序应能额外提高成功率、节约成本或降低风险。
- **用对照验证价值。** 在相同模型、工具、初始条件和预算下，对比空库与启用记忆时的首次成功率、退步案例和执行成本。分别记录调用次数与场景覆盖，不能据此推断收益。同题复跑和未见场景迁移分开验收。
- **随能力变化复评。** 模型或工具升级后，重新评估可选技能，停止默认加载已无增益的经验。精简记忆时保留授权、强制安全检查和结果核验。

### 程序记忆一期 · Windows

```mermaid
flowchart TD
    T["药丸 · 授权录制并核验"] --> D["审核草稿"]
    L[("本机技能库")] -->|模板查重| D
    D -->|用户命名发布| L
    L -->|最近调用结果| P["单技能确认框"]
    P -->|用户确认| E["原控制器执行并核验"]
    E -->|原技能库登记结果| L
    W["独立授权的单窗采集"] --> M["私有程序库 · 归纳、验证、审核"]
    M --> A["Advisor · 程序建议或守卫条件"]
    X["隔离试验 · 题外证据与复位清单"] --> Y["只读调度 · 守卫与步骤"]
    Y --> Z["宿主复核与独立回执 · 成对计分"]
```

- **沿入口改代码。** 药丸从 [ScreenPanel](scripts/pill_screen.py) 的 `review_draft` 和 `authorize` 调用[两处只读提示](scripts/procedural_memory/pill_history.py)，默认开启，`FREEFALL_PM_HINTS=0` 关闭。录制仍需单独勾选。原 [Trails](scripts/screen_control/traces.py) 只收已核验步骤，[Library](scripts/screen_control/skills.py) 继续写版本和调用记录。失败或未知可供人复核，尚不会自动生成纠错程序。
- **迁移时保留宿主职责。** [独立程序库](scripts/procedural_memory/) 不与药丸自动互导。[Advisor](scripts/procedural_memory/advice.py) 只给建议，`HANDOFF` 仍可能带守卫。调用方负责现场事实、应用绑定、未决动作对账、授权、派发和结果核验。Android、iOS、鸿蒙仍需各端适配与验证。
- **试点与产品分开。** [试点工程记录](specs/15-procedural-memory/pilot-engineering.md)覆盖 `induction`、`dispatch_advisor` 和 `benchmarks/procedural_memory/pilot`。不自动接入药丸。实验证据按回合、建议、实际输入和图式版本核对。冻结前先隔离来源，按同题配对计分。不得把[隔离表单结果](specs/15-procedural-memory/pilot-results.md)计作 OSWorld 或跨项目收益。
- **同步验收。** 修改入口、默认开关、统计口径或权限时，同时维护本图、[项目地图](docs/project-map.md)、[看屏指南](docs/screen-control.md)、[阶段规格](specs/15-procedural-memory/spec.md)和[追溯表](docs/system-engineering-trace.csv)。按[验收记录](specs/15-procedural-memory/acceptance.md)复跑对应测试。离线回调、真实桌面和 OSWorld 分开报告。
