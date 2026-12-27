# 01 · 验收记录

基线为 develop@0002f09。先运行 scripts/test_desktop_loop.py 确认缺少闭环模块，再实现接口和药丸绑定。

| 条件 | 证据与复测入口 |
| --- | --- |
| A1 | scripts/smoke_desktop_loop.py --sense 从隔离窗口同时读到 UIA 的 Input、Run、Preview 和 OCR 的 Launch。常驻只覆盖看屏会话。3 Hz 为调度目标。 |
| A2 | scripts/test_desktop_loop.py 拒绝伪造编号、扩展字段、同名控件、过期帧及推理期间的目标替换。真实选择使用本机 llama.cpp 和 Qwen3.8-4B Q4_K_M。首轮三次选控件分别为 6630、341、387 ms，单次样例。 |
| A3 | scripts/smoke_desktop_loop.py --live-fixture 完成 P0 填值、P0 点击、P2 自绘区域点击。--keyboard 试验要求空白且已聚焦的 Edit，路线为 P2、P0、P2。旧版 scripts/smoke_screen_control.py --live-fixture 另测 P1。 |
| A4 | 离线回归包含已存在的结果、停止、未知派发及同一 SQLite 动作核验一次。目标未聚焦的第一次键入被拒绝，测试窗明确恢复输入焦点后通过。 |
| A5 | scripts/smoke_desktop_loop.py --pill 用真实 Tk 药丸入口执行。仅测试内模拟任务确认，独立检查输入值、两个动作各一次和 Finished 状态，关闭时观察线程退出。 |

在本机虚拟环境中运行 scripts/check_long_tasks.py --full，402 通过，4 项 Bash 用例跳过。随后修正旧版三模式预览关闭时的 OCR 管道警告并重测 --preview-only。

未验证混合 DPI 实机和具体企业应用。当前识别任意自绘图标的准确性不足以单独授予点击权限。动态界面、同名目标和未知结果会转给用户，外部业务结果不能只靠界面文字证明。
