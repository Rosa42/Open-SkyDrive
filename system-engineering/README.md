# 系统工程开发套件

当一个子系统达不到预期时，先明确最终任务和不可放宽的条件，再决定是提高部件能力、重新分配功能，还是改变运行方式。这个目录可以单独复制到另一台机器。工具使用 Python 3.11 及以上标准库，不依赖桌面环境、模型、账号或网络。

| 入口 | 什么时候使用 |
|---|---|
| [系统总体设计与方案权衡 SKILL](skills/system-trade-study/SKILL.md) | 让 Agent 按相同任务、相同成功条件评审多个方案 |
| [来源与综合](skills/system-trade-study/references/synthesis.md) · [来源链](skills/system-trade-study/references/lineage.yaml) · [证据](skills/system-trade-study/references/evidence.json) | 区分方法出处、案例和软件设计推论 |
| [总体设计决策](templates/01-decision.md) · [接口与故障](templates/02-interfaces.md) · [验证与确认](templates/03-acceptance.md) | 在开发前明确要求分配，在评审时定位缺口 |
| [成对试验示例](examples/parallel/study.md) · [追溯表](examples/parallel/requirements.csv) | 用真实调度器和模拟延迟记录复算，查看一项明确保留的开放问题 |
| [命令行工具](tools/study.py) · [工具测试](tools/test_study.py) | 初始化评审、检查追溯、计算时延与期限内完成数 |
| [Open-SkyDrive 当前系统设计](https://github.com/Rosa42/Open-SkyDrive/blob/develop/docs/system-engineering-design.md) | 在完整项目中看 01–12 阶段的分工、代码、验证及缺口 |

## 只下载这一套工具

从一个还没有同名目录的位置运行。若已有完整仓库，直接进入 system-engineering 即可。

~~~powershell
git clone --depth 1 --filter=blob:none --sparse --branch develop https://github.com/Rosa42/Open-SkyDrive.git sky-engineering
Set-Location -LiteralPath sky-engineering
git sparse-checkout set system-engineering
Set-Location -LiteralPath system-engineering
~~~

## 调用 SKILL

无需安装即可让 Agent 读取本目录的 `skills/system-trade-study/SKILL.md`。若要作为 Codex 用户技能安装，将完整的 `system-trade-study` 目录复制到技能目录，保留其 agents 和 references。以下 PowerShell 命令遇到同名技能即停，避免覆盖工作机的本地定制。

~~~powershell
$homeDir = if ($env:CODEX_HOME) { $env:CODEX_HOME } else { Join-Path $HOME ".codex" }
$skills = Join-Path $homeDir "skills"
$dest = Join-Path $skills "system-trade-study"
if (Test-Path -LiteralPath $dest) { throw "已存在同名技能，请先比较版本" }
New-Item -ItemType Directory -Path $skills -Force | Out-Null
Copy-Item -LiteralPath ".\skills\system-trade-study" -Destination $dest -Recurse -ErrorAction Stop
~~~

可直接交给 Agent 的评审请求如下。

> 使用 $system-trade-study 评审当前项目中最受限的一条任务路径。先从代码找实际基线。用相同输入、授权和最终成功判据比较原方案、改进单一部件、重新分配责任三种做法。记录哪项要求交给谁、跨接口需要什么证据、会增加哪些成本，以及哪些结果会推翻建议。使用本套件生成一份评审底稿，填写追溯表。没有实测的项目保持开放，不触发业务写入。

## 在项目中使用

以下命令以本目录为工作目录。先跑自检和案例，再为一次设计决策创建新目录。

~~~powershell
python -m unittest discover -s tools
python tools/study.py check examples/parallel/requirements.csv
python tools/study.py compare examples/parallel/pairs.csv --deadline-ms 180
python tools/study.py init ../review-001
~~~

1. 在新目录填写 01 的任务与分配表，写清禁止项、基线、替代方案、资源余量和撤回条件。
2. 在 02 约定接口、身份和版本，指定丢回执时的第一步。将成功、反例和故障恢复的断言写入 03。
3. 按下面的字段填写 requirements.csv。运行 `python tools/study.py check ../review-001/requirements.csv`。默认按表格目录解析文件引用，跨目录评审可用 `--root 项目根目录`，两列路径均从指定根目录开始。
4. 在相同起止事件和工况下运行配对试验。不同设备、冷热启动或不同终点分表，失败也保留。把实测结果和仍未验证的事项回填 03，再决定是否合入。

### 追溯表约定

| 字段 | 含义 |
|---|---|
| id、requirement | 唯一父要求编号与可观察判据 |
| owner、mechanism | 对判据负责的一方与具体分配机制 |
| interface、on_failure | 接口或交接点、证据缺失时的行为 |
| verification、counterexample | 正向核验与能推翻结论的反例 |
| level | model 表示分析模型，simulation 为仿真，fixture 为隔离环境，live 为对应的真实对象，pending 为未测 |
| result | pass、fail、open。只代表本行描述的范围。pending 只能是 open |
| implementation、evidence | 对应实现或设计文件、实际证据文件。使用根目录以内的相对路径。仅 open 允许留空 |

`check` 检查列、编号、必填项、状态组合、文件是否存在且非空、路径是否越界。它无法证明文档所述结果为真。退出码 0 表示结构通过且没有 fail，1 表示有 fail 或严格模式下有 open，2 表示输入或文件错误。加 `--strict` 要求所有行关闭。示例刻意保留一项待测，严格模式应返回 1。

### 时延表约定

[pairs.csv](templates/pairs.csv) 每行一个唯一工况编号及同一任务的两次运行。baseline 和 candidate 各有首个有效结果和终点两个毫秒数，从同一起点计时。未确认填大写 MISS，首步确认但最终失败时仅终点填 MISS。动作未获批准的正确拒绝另建反例表，不能塞进有效任务冒充完成。

`compare` 按全分母最近秩计算 P50 和 P95，未确认排在末尾，分位落在未确认项上就显示 MISS。低于 30 对时只展示 P50 和原始计数。confirmed 为取得终点的次数，on_time 为在包含边界的期限内取得终点的次数。脚本不替你判断结果正确性、样本独立性或统计显著性。

## 维护

完整仓库原有的 `skills/system-trade-study` 是维护源，本套件携带可独立复制的同内容副本。更新技能时同步整棵目录并执行工具测试。测试在完整仓中比较相对文件清单和内容，独立使用时核对随包资源。用户安装的本地副本不会自动改动。只提交经过审查的合成记录，切勿把令牌、桌面截图、用户原文或内部工单加入示例。
