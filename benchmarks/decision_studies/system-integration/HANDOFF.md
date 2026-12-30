# 编辑交还时的字幕证据

## 问题和范围

full-19 的 C2 公开记录中，第二次接管后有完整交还终稿。第 1369 帧仅验收 16/18 行且早于起声，必须排除。第 1373、1378、1383、1388 帧均为 17/17，交还首行末尾先出现长破折号，后出现短横。没有记录面板几何与逐级拒因，无法由总行数推断交还通过，更无法断言本次缺陷就是现场失败原因。full-19 的首次交还及 full-18 的三次交还均曾成功。

静态检查发现 [edit_view](../../semantic_perception/edit_steps.py) 用归一后的交还行建立索引，投影去重却按未经归一的字符查找。同一批次、相同原文的短横行也可能漏查。修复范围限于交还行的重复投影与 [Handoff](../../semantic_perception/edit_handoff.py) 的拒因可观测性。

## 验收条件与实施顺序

1. 在 [合成用例](../../semantic_perception/test_handoff_evidence.py) 中先复现直接行与父级投影完全相同、行末分别为三种横线的情况。查找使用建表时的索引。仅当该交还行原文逐字相同、采集序号及时间相同、直读框与投影行框四边相同、匹配唯一时，允许在布局视图隐藏重复文字。保留父对象、原始数据及其他段落的既有判断。
2. 验证横线不一致、同位置多候选、相近但错框、错戳、缺失或不完整证据都不能借此合并。索引归一只能找候选。复核仍要求两次独立采集、同一面板和有效终稿。仅凭一读、回声、旧终稿、语音断流或后续普通请求均不得结束暂停。
3. 在等待交还期间，仅在拒因变化时记录固定英文枚举和观察帧号。能区分来源失效、读数不足、面板核验、读数不一致、终稿及时间对齐问题。拒因事件不包含语音、字幕、对象、区域、目标或模型输入。保留原有成功日志。拒因不参与控制权判定。
4. 先记录失败，再实现并复核相关编辑测试与 Ruff。不得调整暂停边界、启动跨任务恢复、扩大模型权限或改变执行与回执流程。本次不操作现场、不重放录像。离线验收无法推断线上得分。

## 执行记录

按项目环境补入本地 OpenCV 路径后，在原实现运行新测试，6 项失败、8 项通过。两种横线找不到同批回声，长破折号误合并单像素偏移与同址多候选，双读无法确认，缺少拒因日志。最初仅用根虚拟环境时缺少 cv2，收集失败不计入上述结果。

第一轮修复后 243 项通过。补测两个父级争用同一行、非直接文字和父子编号重复时，3 项失败，说明“一个父级只找到一个候选”还不够。对这些情况保留原画面全部证据，避免删掉有歧义的文字。最终 7 个文件共 248 项通过，其中 19 项为新增定向用例。三个 Python 文件的 Ruff 检查通过。

~~~powershell
$b = "benchmarks/semantic_perception"
$env:PYTHONUTF8 = "1"
$env:OPENBLAS_NUM_THREADS = "1"
$env:PYTHONPATH = "$PWD/$b;$PWD/src;$PWD/scripts;$PWD/.venv/Lib/site-packages;$PWD/.scratch/arena-edge/.venv/Lib/site-packages"
& .venv/Scripts/python.exe -B -m pytest -p no:cacheprovider -o addopts= -q --tb=short "$b/test_handoff_evidence.py" "$b/test_edit_handoff.py" "$b/test_edit_handoff_prefix.py" "$b/test_edit_projection.py" "$b/test_edit_return.py" "$b/test_edit_steps.py" "$b/test_edit_successor.py"
ruff check --no-cache "$b/edit_handoff.py" "$b/edit_steps.py" "$b/test_handoff_evidence.py"
~~~

Ruff 使用本地缓存的 0.17.8 可执行文件。新增事件 edit_handoff_wait 只有 event、seq 和 reason 三个业务字段。运行器仍统一附加相对时间。下表用于解释状态变化，不能据此计算被拒帧数。

| reason | 含义 |
| --- | --- |
| await_read / read_timing | 暂无完整同源采集，或新读数早于接管、已过期 |
| notice_missing / panel_conflict / panel_unbound | 未找到交还整句、面板结构冲突、直接证据无法绑定 |
| need_second_read / read_spacing | 只有一次有效读取，或两次读取的时间间隔不合要求 |
| panel_changed / projection_changed | 两次读取的面板、消息或投影对应关系有变化 |
| await_final / voice_timing / voice_mismatch | 等待有起点的当前终稿、时间未对齐、语言条件不满足 |
| scope_changed | 来源、视觉代次、语音连续性发生变化，或当前帧重置 |

既有交还判据保持不变。只有对应短句的同行投影改用一致索引并严格核对原文和矩形。普通段落仍采用原有的重叠检查。未启用跨任务解锁，未做现场复测。
