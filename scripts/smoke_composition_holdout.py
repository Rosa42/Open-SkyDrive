"""First evaluation set authored after freezing planner c862a8d. Never use as planner examples."""

import multiprocessing as mp
from pathlib import Path
import sys

from smoke_composition_planner import Case, run, ensure_dpi_aware


CASES = (
    Case("创作一条提醒游客爱护珊瑚的标语，只预览", (1,), False, False, expected=("珊瑚",)),
    Case("拟一则简短公告，告知读者周五闭馆一天，仅预览", (1,), False, False, expected=("周五", "闭馆")),
    Case("写一首含有萤火虫和池塘的短诗，只看成稿", (1,), False, False, expected=("萤火虫", "池塘")),
    Case("起草一句邀请大家来宁波的中文广告语，然后翻译成英语，只预览", (1, 3), False, False, expected=("Ningbo",)),
    Case(
        "把下面这段话译成英文，填入新记事本，别存盘。原文：小雨在图书馆发现了一把红色的雨伞。",
        (3,),
        True,
        False,
        expected=("library", "red", "umbrella"),
    ),
    Case(
        "把这段话概括成一句话，放进记事本。原文：车站广播说，因大风，去青岛的轮船停航。乘客可以在柜台退票。",
        (4,),
        True,
        False,
        expected=("青岛", "大风", "退票"),
    ),
    Case(
        "从以下文字中提取房间号和姓名，放到新记事本。原文：报到处在一楼。陈欣住在305室，离电梯很近。",
        (5,),
        True,
        False,
        expected=("305", "陈欣"),
    ),
    Case(
        "把这段话润色为礼貌的请求，写入记事本。原文：请你星期二前把表格给我。",
        (6,),
        True,
        False,
        expected=("星期二", "表格"),
    ),
    Case(
        "把我选定的句子翻译成英文，写入新记事本，并保存一份 TXT",
        (3,),
        True,
        True,
        "我们在周日骑自行车去了公园。",
        ("Sunday", "park"),
    ),
    Case(
        "将选中的通知改写得更亲切，放进记事本，另外创建 TXT 副本",
        (2,),
        True,
        True,
        "社区花园周六开放，欢迎参观。",
        ("周六", "花园"),
    ),
    Case(
        "概括选区内容，放入记事本，同时输出一份 TXT",
        (4,),
        True,
        True,
        "蓝队比分落后，最后一分钟连进两球，反败为胜。",
        ("蓝队",),
    ),
    Case(
        "请提取选中文字中的地点和时间，再翻译为英文，放到记事本并导出 TXT",
        (5, 3),
        True,
        True,
        "活动将在周一上午于北京举行，请自带纸笔。",
        ("Monday", "Beijing"),
    ),
)


if __name__ == "__main__":
    if sys.argv[1:] != ["--isolated"]:
        raise SystemExit("Use --isolated. The desktop fixtures require uninterrupted foreground access.")
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    sys.exit(int(run(CASES) != len(CASES)))
