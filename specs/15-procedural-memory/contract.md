# T015 跨模块契约（开发前冻结）

Python 包 scripts/procedural_memory，运行环境 PYTHONPATH=scripts;src，使用仓库同级主树的 .venv/Scripts/python.exe 只读依赖。没有导入时副作用。共享 schema 由主编排者维护。所有时间均用 UTC 整数毫秒，now 参数可注入。所有 ID 均为 32 位小写十六进制字符串（产生时 uuid4().hex）。使用 Path 指向私有数据库文件，SQLite 禁止向任意列写未经核准的输入。拒绝参数用 ValueError 或子类，磁盘、依赖故障应传播。

## 公共 contract.py

- Profile(scope: str, version: str, goal: str, fields: tuple[str,...], buttons: tuple[str,...], states: dict[str,str])。冻结配置，scope 为预先批准的进程文件名/窗口类规范小写，version 与 goal 是本机公开短标识，fields 和 buttons 是已批准的公开控件别名。总数 1–12，按钮至少一，控件与公开状态标签无重名。states 的键只允许 idle、checking、valid、invalid、ready，均必需。Profile.key 属性为 32 位配置指纹，事件和知识库不保存标签。Profile.load(path) 从显式 JSON 加载。fields、buttons 序号分开，零起点。
- STATES = ("idle","checking","valid","invalid","ready","unknown")。所有动作、状态、结果均用有限枚举，不能持久化输入值、标题、原始按键、任意对象名或系统错误字符串。assert_id(s) 校验 ID 并返回原值。
- Pattern(kind: str, fields: tuple[int,...], button: int, wait_for: str, when: str) 不可变。kind 为 program/guard/recovery/semantic。fields 是输入槽顺序（0..10 不重复），button 是调用编号（0..11）。wait_for 为 valid 或 none。when 为 any/checking/invalid/valid/idle。guard 的 fields 必空且 when=checking/invalid，checking 等待 valid，invalid 必停（none）。recovery 在已证无隐藏效果、可重新观察时提出，不能重新调用未决写入。semantic 为控件关系信息。Pattern 有 .encode() -> str，Pattern.decode(text)，.check(profile) 校验越界，.key 为 32 位内容指纹。
- Draft(profile: str, pattern: Pattern, sources: tuple[str,...])，profile 为 Profile.key，sources 为去重会话 ID，有至少一项。纯数据不可执行。Candidate.key 指代内容时使用 draft.pattern.key。跨模块只传批准的 Session ID，不传用户文本。

## A2 记录与归并 trace.py、mining.py

- TraceStore(path: Path)，.start(profile: Profile, mode: str, *, consent: bool, now: int, parent: str|None=None) -> str（session）。mode 为 routine/demo/correction/skydive。parent 是可选纠错会话。一次会话绑定单窗，换对象换段。授权过期或中断不得自动恢复。重复事件主键去重，拒绝缺口晋级。可选传入 origin 表示独立来源组 ID。
- .append(session, seq: int, kind: str, slot: int, state: str, *, now: int, actor="unknown")。序号从 1 开始。kind 为 edit、invoke、state、gap。slot 在 edit/invoke 时为零起点编号，其他为 -1。state 为采集时状态（invoke 时为动作前态），后续 state 记录新观察。actor 为 unknown/user/skydive/app，未知不可上调。会话状态 .pause(session)、.resume(session, *, consent: bool, now: int)、.finish(session, *, now: int)、.events(session)、.delete(session)。.exists(session) -> bool 可用且未撤销。以可审查的类型公开 sessions() 和 events()。
- mining.Miner(store: TraceStore).process() -> list[Draft]。幂等增量处理，返回所有当前候选，已删除来源不得复活。单次 demo 可提案，无标注 routine 至少两个独立来源组。可把 checking 后失败、等待 valid 后再调用成功的纠错分解为 guard、recovery，干净成功部分提议 program 和 semantic。证据不足不发布。无间断样例 edit(0,idle) → state(checking) → state(valid) → invoke(0,valid) → state(ready)。

## A3 审核与自演进 catalog.py、ranking.py

- Catalog(path: Path)。.publish(draft: Draft, *, approved: bool, validation: str, now: int, replace: str|None=None) -> str，新版本 ID。validation 为外部验证记录 ID，发布调用方先核来源存活和验证内容，原版不篡改。返回 .get(mid) -> Entry。有 .mid .profile .pattern .sources .status .version 属性。 .entries() 枚举，.rank(profile: str, *, now: int, policy="dynamic") -> list[Entry]，policy 为 static/frequency/dynamic，只排 program，稳定同分。 .guards(profile: str, button: int) -> list[Entry] 返回全量已批准适用的规则，不做频次过滤。
- .record(mid, run: str, outcome: str, *, now: int) 去重，outcome 为 success/failure/unknown。 .feedback(mid, run, positive: bool, *, now: int) 每次已用运行最多一票，允许改评。 .stats(mid, *, now: int) -> dict，含 created_at, updated_at, last_used_at, last_verified_at, use_count, success_count, failure_count, unknown_count, positive_feedback_count, negative_feedback_count, feedback_rate, verified_success_rate, independent_evidence_count, confidence, status, 近期频次与评分解释。未评价和未知分母返回 None。
- .revoke(mid)、.withdraw(session) 撤销来源关联版本，.rollback(mid, *, approved: bool, now: int) 恢复上一仍合法版本。重验和休眠接口按契约扩展。显式禁用和删除优先于评分和回滚。

## A4 独立 Windows 记录 windows_source.py

- record_window(store: TraceStore, profile: Profile, hwnd: int, mode: str, *, consent: bool, seconds: int, parent=None) -> str。可见本机命令行，限授权窗口，交互可暂停、恢复、停止。默认关闭。模块内分离可测试的事件转换和 Windows 读取。直接绑定窗口与前台身份，保护字段和额外数据严格排除。独立原生控件验收只允许本进程创建的无激活离屏窗口或独立非交互桌面，绝不改变当前桌面或解除锁屏。任何替身必须单列，不可将绑定例外带到产品。

## B/C

主编排者负责 contract.py、验证发布与删除协调、在线消费、SkyDive 受限入口和实验。入口有权读取的仅为公开配置、已验证记忆和当前用户请求，不能获取训练事件或评测裁判。将记录授权与写入授权分开。未显式启用时保留原有 CLI、药丸、Journal、轨迹学习和模型调用语义。
