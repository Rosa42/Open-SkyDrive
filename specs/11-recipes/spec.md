# 11 从授权轨迹提炼组合技能

范围为阶段 08 的本机短文本任务、阶段 09 等待和条件交付。不能默认监听桌面，不能把录制当成日后读取或写入的授权。用户可以通过「记录组合 <完整任务>」主动开启，交付和读回后才提取结构。一次可提案，重复结构合并，任何一次仅预览、取消、部分交付、跳过、恢复改派或回执未知均不能入库。

1. R11.1 核实账本中的计划结构、能力版本、处理编号、输入输出依赖、原稿指纹和所有节点状态。仅保存受限结构、变量槽位及前置条件，失败即停止或引导核对恢复。正文、等待词、文件路径、窗口、自由文本和坐标不入技能库。
2. R11.2 「审核组合」展示待审结构，显式命名并同意后才发布。名称唯一，结构或版本漂移拒绝。用「组合技能 [关键词]」查找，至多 20 条。仅显示调用次数、读回核验成功率、创建时间、最近调用时间。
3. R11.3 「回放组合 <名称> <新任务>」使用已审核骨架免规划，仍由本地编译器核对新请求，重新取选区、观察或选择全新目标，确认后使用 09 同一执行器。不得复用旧正文、窗口或文件。预览和撤销不计入调用。调用以确认交付后的唯一 run 计，崩溃、跳过或部分成功不能计核验成功。
4. R11.4 独立子 Agent 验证错绑、重放、提权、隐私和统计。用新输入、不同应用实例和文件位置验证端到端读回。

接口约定 `composition.recipes.Store(runtime)` 使用 runtime.path。record(preview, *, approved=False) 返回结构编号；drafts() 返回编号列表；publish(key, name, *, approved=False)；lookup(name) 返回不可变配方；resolve(name, request, *, wait=False, optional=False) 返回供 compile_graph 核对的提案字典；search(query="") 返回名称列表；stats(name) 四键 calls, success_rate（0 到 1）, created, last_used；deliver(name, preview, stop, *, approved=False, path=None, gate=None, skip_existing=False) 包装 Runtime.deliver。拒绝均用 Refused。
