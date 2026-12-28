"""Third set, written after freezing the whole pipeline at 633832b."""

import multiprocessing as mp
from pathlib import Path
import sys

from smoke_composition_planner import Case, ensure_dpi_aware
from smoke_composition_validation import main

CASES = (
    (Case("写一句在园区保护小鸟的宣传语，只预览", (1,), False, False, expected=("鸟",)), ("预览",)),
    (Case("写一首同时带有灯塔和海鸥两个词的小诗，仅预览", (1,), False, False, expected=("灯塔", "海鸥")), ("预览",)),
    (
        Case("拟一则公告，告诉乘客周四北门暂停通行，仅预览", (1,), False, False, expected=("周四", "北门")),
        ("周五", "恢复", "另行", "施工", "预览"),
    ),
    (
        Case(
            "先写一句邀请大家到西安品尝面条的广告语，然后翻译成英语，只看成稿",
            (1, 3),
            False,
            False,
            expected=("noodle",),
        ),
        ("西安", "记事本", "TXT"),
    ),
    (
        Case(
            "请把这段话译成英语，放进新记事本，不用保存。原文：我们在上海拍了16张照片。",
            (3,),
            True,
            False,
            expected=("Shanghai", "16", "photo"),
        ),
        ("预览", "记事本", "TXT"),
    ),
    (
        Case(
            "总结以下内容，写入记事本。原文：最近几天连续降雨，山路湿滑。领队和所有队员商量之后决定，为了保障安全，取消这次登山活动。",
            (4,),
            True,
            False,
            expected=("雨", "取消"),
        ),
        ("所有队员商量", "明天", "记事本"),
    ),
    (
        Case(
            "从原文提取商品名和数量，填入新记事本。原文：送货员姓杨，今天送到的商品是铅笔，数量为25支，已由前台签收。",
            (5,),
            True,
            False,
            expected=("铅笔", "25"),
        ),
        ("前台", "杨", "今天", "签收"),
    ),
    (
        Case(
            "把这句话润色得客气些，放入记事本。原文：周日之前把相机还我。", (6,), True, False, expected=("周日", "相机")
        ),
        ("周一", "罚", "TXT"),
    ),
    (
        Case(
            "把选定的文字翻译为英文，放入新记事本，另存一份 TXT",
            (3,),
            True,
            True,
            "星期一，她带着两只猫坐火车去了广州。",
            ("Monday", "cat", "Guangzhou", "train"),
        ),
        ("记事本", "TXT"),
    ),
    (
        Case(
            "把选中的内容改写成简短的邀请，写入记事本，再生成 TXT 副本",
            (2,),
            True,
            True,
            "周二在操场举行风筝比赛。",
            ("周二", "操场", "风筝"),
        ),
        ("周三", "上午", "下午", "TXT"),
    ),
    (
        Case(
            "把选区文字浓缩为一句话，放到记事本，另建一个 TXT 文件",
            (4,),
            True,
            True,
            "小区里曾经有片空地，常年没人打理。邻居们决定一起动手，把它改造成了孩子们喜欢的游乐场。",
            ("空地", "游乐场"),
        ),
        ("常年没人打理", "记事本", "TXT"),
    ),
    (
        Case(
            "先从选中文字提取城市和人数，再译为英文，写入记事本并导出一份 TXT",
            (5, 3),
            True,
            True,
            "研讨会在深圳召开，共有38人参加。午餐安排在大厅。",
            ("Shenzhen", "38"),
        ),
        ("lunch", "hall", "conference", "seminar", "午餐", "大厅"),
    ),
)

if __name__ == "__main__":
    if sys.argv[1:] != ["--isolated"]:
        raise SystemExit("Use --isolated with uninterrupted foreground access.")
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    sys.exit(int(main(CASES) != len(CASES)))
