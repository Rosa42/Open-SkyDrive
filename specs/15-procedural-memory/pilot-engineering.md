# 程序记忆试点工程记录

```mermaid
flowchart TD
    A["冻结任务、模型、权限和预算"] --> B["同题复位三次 · 只作筛查"]
    B --> C["独立新回合 · 四组交错运行"]
    C --> D["决策侧记录查询、守卫与采纳"]
    C --> E["宿主侧记录复位、读取、动作与核验"]
    D --> F{"按试验和回合逐条对齐"}
    E --> F
    F -->|缺失或异常| G["保留计划分母 · 阻止发布"]
    F -->|完整可核| H["按场景及版本统计 · 按题配对"]
    H --> I["重算归档并核对原始证据摘要"]
```

## 阶段一　清单与回执

在专题工作树根目录运行，示例使用一个新的私有目录。生成清单不启动模型或虚拟机。

```powershell
$batch = [Guid]::NewGuid().ToString("N")
python -B -m benchmarks.procedural_memory.pilot.plan $batch ".scratch/pilot-$batch"
python -B -m pytest -p no:cacheprovider benchmarks/procedural_memory/test_pm_pilot.py
```

[计划生成器](../../benchmarks/procedural_memory/pilot/plan.py)固定[30 题清单](../../benchmarks/procedural_memory/osworld_pilot.csv)的内容摘要。`calibration.jsonl` 共 90 行，A 空库每题三次，固定零温和零种子。`contrast.jsonl` 共 120 行，按原表顺序轮换 A 原策略、B 状态守卫、C 程序、D 联用。策略不接收题号、分组、评测标签或期望结果。与正式 C/E/F/T 清单分开保存。

[回执校验器](../../benchmarks/procedural_memory/pilot/receipts.py)只接受两份受信、脱敏的事件流。以 `trial` 连接，`ordinal` 来自实际启动日志，复位回执逐次不同，同题初态一致。每个决策按 `seq` 唯一，查询按列表次序记录，至多一个建议，以回合、决策序号和版本标识。宿主见证动作 ID、类别、绑定、采纳版本、送达状态、后帧与独立后效。触发守卫只可等待或停止。未决不得重发或宣称成功。输入原文和截图不进入归档。

[汇总器](../../benchmarks/procedural_memory/pilot/report.py)接受运行前另存的 `preregister` 摘要。`build` 对缺行保留位置并拒绝给出完整均分。`archive` 仅向新目录发布整批文件，旧结果保留。`replay` 用受信调用方另存的结算摘要重算分母和配对差值。两份摘要分别约束预登记配置和实际证据，不能证明上游陈述真实。撤回源必须由宿主传入撤回清单并停止使用所有依赖版本。

| 产物 | 使用方法 |
| --- | --- |
| `freeze.json`、`traces.jsonl`、`witnesses.jsonl` | 检查策略、评分器、权限、预算、来源、版本、清理、每次输入和终态。 |
| `scenarios.jsonl`、`versions.jsonl` | 同一建议重查不重复计采纳。按场景、配置、版本统计次数，分别保留零调用与未知。 |
| `differences.jsonl`、`summary.json` | 报告满分挽回与退步、部分分差、无纠错首次完成、模型请求、令牌、端到端毫秒和可选库字节数。按题配对重采样 5,000 次，单题不估区间。 |

**审计修订。** 两位审查者分别复现更换得分却共用归档摘要、调换动作或断开帧链、同一技能双版本、迭代器耗尽绕开撤回、守卫直接判不可行等问题。已分离预登记与结算摘要，补齐动作类型和绑定核对，逐项加反例。真实 Verified 回合还要求可核实模型成本、正式步数和完整评分时至少 80 秒固定等待。证据强度仍取决于宿主实际隔离、观测与对账。
