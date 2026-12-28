# 07 · 同稿交付验收

先运行 test_composition.py，缺少 composition.engine。增加实现后首次测试发现 Windows 8.3 路径与展开路径不同，被误当重定向。已改为拒绝实际重解析点、非固定磁盘及已存在文件，临时目录双交付通过。

| 条件 | 本机证据 |
| --- | --- |
| D1 | 手写图中节点乱序。检查器拒绝循环、孤立节点、错稿、错类型、遗漏和额外写入。两个转换可串联。 |
| D2 | scripts/smoke_composition.py --selection-fixture 用隔离 Win32 RichEdit 选中三个词中的一个，连续读回两次一致，取消选择后拒绝。普通 Edit 在本机未提供 UIA TextPattern，保留拒绝，不读取全部文字。模拟选区变化后不写文件。 |
| D3 | 单元测试拒绝伪造预览、缺失路径、覆盖、停止、运行时重建后旧引用。只有确认后才打开新窗口。 |
| D4 | 模拟写入结果未知，SQLite 标记 unknown，后续文件不生成。检查数据库字节无正文、要求和路径。进程意外中断时 started 需人工核对，当前不自动续跑。 |
| D5 | scripts/smoke_composition.py --live-notepad 用本机 Qwen 一次生成 117 字符，真实记事本和临时 TXT 重新读取均逐字匹配。脚本限定测试内容，代答批准，留下一份未保存的新记事本，临时文件在退出时清理。旧故事 --preview-only 通过。 |

运行 scripts/check_long_tasks.py 共 139 通过及 17 个子测试。两个桌面测试需在 Windows 项目虚拟环境中单独运行。本阶段没有使用模型规划，不据此判断泛化能力。
