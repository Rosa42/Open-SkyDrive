# 项目入口与程序记忆

```mermaid
flowchart LR
    P["Freefall-Pill.cmd"] --> V["看屏"]
    V --> D["轨迹 · 审核"]
    V --> K["技能 · 预览并运行"]
    L["desktop-skills.db"] -->|读活跃模板| D
    L -->|读指定版本回执| K
    D -->|用户发布| L
    K -->|用户确认| C["原有 Controller / worker / Journal"]
    W["独立终端 · 授权录制"] --> T["独立轨迹库"] --> M["归纳、验证和发布"]
    M --> A["Advisor · 只读建议"]
```

本页标记程序记忆在 Windows 上的实际入口。其他桌面模块见[系统详细设计](system-engineering-design.md)和[阶段索引](../specs/README.md)。

| 入口 | 实际读取与使用 | 决定权 |
|---|---|---|
| [药丸看屏](../scripts/pill_screen.py) → 轨迹 → 审核 | [Trails](../scripts/screen_control/traces.py) 保管用户授权的本机样本。[只读提示](../scripts/procedural_memory/pill_history.py) 在当前应用已发布的有效版本中查找相同动作序列。 | 用户选择发布、丢弃或取消。取消会保留草稿。 |
| 药丸看屏 → 技能 → 预览并运行 | [Library](../scripts/screen_control/skills.py) 绑定应用和版本。直接选择或匹配单个技能时，确认框可展示该版本最近 16 次调用中各结果的数量。别名归到同一版本。没有历史记录就不提示。 | 仍由用户确认，[控制器](../scripts/screen_control/loop.py) 选择和核验，[worker](../scripts/screen_control/worker.py) 复核派发。流程编排和端云协同没有新增提示。 |
| [Windows 单窗采集](../scripts/procedural_memory/windows_source.py)及[本机管理](../scripts/procedural_memory/__main__.py) | 使用另行指定的私有目录、已审配置、独立试验与明确授权。[发布器](../scripts/procedural_memory/release.py) 处理来源有效期、版本和撤回。 | 采集、发布分别授权，不自动与药丸互写。 |
| [Advisor](../scripts/procedural_memory/advice.py) 与 [Freefall 会话适配](../scripts/procedural_memory/freefall_bridge.py) | 调用方提供库身份、已审效果映射和当下事实。按版本返回程序建议或等待、停止条件。 | 适配器默认关闭。未自动注册到原生客户端、药丸或桌面执行器。 |

两处药丸提示默认开启。要临时关闭，先退出药丸，再在 PowerShell 中运行以下命令。开关不改变录制选择、访问授权和结果核验。

```powershell
$env:FREEFALL_PM_HINTS = '0'
.\Freefall-Pill.cmd
```

恢复时在同一终端移除 `Env:FREEFALL_PM_HINTS` 并重启。若授权时的应用已变化，重新打开看屏选择目标。查看独立库操作方法及测试范围请读[第一期验收记录](../specs/15-procedural-memory/acceptance.md)。
