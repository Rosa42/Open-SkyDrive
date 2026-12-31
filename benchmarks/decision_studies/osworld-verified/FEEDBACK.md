# 动作反馈与正式评测的能力缺口

首轮 [Lite 策略](POLICY.md)记录了环境实际请求的动作类型与耗时。它不能回答模型主动结束还是重复保护触发结束，也看不到点击后局部是否变化。本次补测限于离线构造场景和本机模型协议，不能反推首轮未记录的事实。

## 可观察的反馈

1. 对已校验的单条输出，分别记录模型提议类型、策略选择类型、是否由重复保护改写。选择仅为待发送的指令。送达、丢失和评分以运行环境记录为准。
2. 只有同一题中收到下一次观察，且已确认历史的末项与上一选择一致，才记录相邻帧有变化的像素数。点击类另记建议点周围半径 48 像素的正方形区域中变化的像素数与区域面积。以图像边缘裁剪，每个像素的任一 RGB 通道变化都只计一次。最后一次决定、未确认结果、缺失帧、不匹配时保留未知。
3. 输出不含画面、位置、按键值、输入内容、指令和任务号。上层报告仍使用公开题号对应环境终态。当前任务内仅为计算反馈和重复保护短暂持有画面，换题清空。反馈不进入模型提示，不影响动作授权，不凭单次帧差判定成功。
4. 通过合成场景验证局部与远处同时改变、边角裁剪、拦截与主动结束区分、历史不符和跨题清理。后续遇到界面近似不动，应检查焦点和命中区域，再判断是否需要重新定位。光标、时钟、悬停和动画都会产生变化，不能单凭局部变化证明选对。

## 正式版额外动作

[固定清单](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/evaluation_examples/test_nogdrive.json)的 360 份定义中有 26 份把 `evaluator.func` 设为 `infeasible`。[固定版终态评分器](https://github.com/xlang-ai/OSWorld/blob/ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42/desktop_env/desktop_env.py#L545-L557)要求最后一步明确为 `FAIL`。只会 `DONE` 的策略在这部分没有得分机会。只在正式版开放独立的 `infeasible` 决策以及原适配器支持的右键、双击、垂直滚动。区分不可行与中止。任何超时、格式错误和自动保护均不得转成 `FAIL`。不向模型透露类别或分布。Lite 保留原动作集。

在已备齐公开任务文件的裸仓库上可独立核对数量，不执行任务配置。在下列代码所在进程中不创建策略对象。

~~~python
import json
import os
import sys
from pathlib import Path

sys.path.insert(0, "benchmarks/decision_studies/osworld-perception")
import check_cards as cards

repo = Path(os.environ["OSWORLD_REPO"])
names = cards.tasks(json.loads(next(cards.read(repo, ["test_nogdrive"]))))
files = cards.read(repo, ["examples/" + name for name in names])
print(len(names), sum(json.loads(data)["evaluator"]["func"] == "infeasible" for data in files))
~~~

## 实测边界

Windows 本机使用同一 GUI-Owl 2B Q8，输入 1920×1080 的合成灰底图。两套协议都能返回结束、Tab 和中心点。在正式版约束下，要求向下滚动三格得到 `dy=-3`，要求双击中心得到 (960,540)，右键得到 (960,536)，纵向偏离中心 4 像素。测试未向系统派发这些动作。

两个不可行对照（同时将整屏变为纯黑及纯白、明确要求报告逻辑上不可行）均给出普通结束。重新安排提示后仍如此。另试把终止分成成功、不可行和中止三种状态，模型能遵循显式不可行指令，却在互斥颜色目标上尝试点击，且把缺少授权误判为不可行。这个变体没有写入运行策略。**可表达不可行的接口已打通，模型能否可靠判断仍未通过验证。** 不根据任务编号、文案匹配或分数补判。

两个试验目录的离线测试在增加反馈后共 158 项通过，Ruff 通过。未用新记录器重新计分首轮，也未在正式来宾上实测。模型调用涉及的统计只用于复核测试能力边界。
