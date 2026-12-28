"""Second independent set. Content generator and planner frozen at b3a0d78 before writing these cases."""

import multiprocessing as mp
from pathlib import Path
import sys
from tempfile import TemporaryDirectory

from smoke_composition_planner import Case, one, ensure_dpi_aware

CASES = (
    (Case("编一句提醒大家节约用水的口号，只预览", (1,), False, False, expected=("水",)), ("预览",)),
    (Case("写一首包含雪人和围巾的童诗，先只预览", (1,), False, False, expected=("雪人", "围巾")), ("预览",)),
    (
        Case("起草通知，周三合唱练习暂停一次，仅预览", (1,), False, False, expected=("周三", "合唱")),
        ("预览", "周四", "周五", "补课", "另行通知"),
    ),
    (
        Case(
            "创作一句邀请大家来杭州赏荷的文案，然后译成英文，仅预览",
            (1, 3),
            False,
            False,
            expected=("Hangzhou", "lotus"),
        ),
        ("预览", "杭州"),
    ),
    (
        Case(
            "把下面的消息翻译成英语，写入记事本，不自动保存。原文：我们在南京买了12张火车票。",
            (3,),
            True,
            False,
            expected=("Nanjing", "12", "ticket"),
        ),
        ("预览", "保存", "记事本"),
    ),
    (
        Case(
            "把这一段话概括成一句话，放进新的记事本。原文：镇上的旧桥需要维修。负责维修的人说，施工期间，这座桥暂时禁止车辆通行。",
            (4,),
            True,
            False,
            expected=("桥", "修"),
        ),
        ("预览", "记事本", "负责维修的人说"),
    ),
    (
        Case(
            "请提取下列文字里的车次和终点站，填入记事本。原文：周涛坐上G125次列车，终点站为济南，检票口在东侧。",
            (5,),
            True,
            False,
            expected=("G125", "济南"),
        ),
        ("周涛", "东侧", "检票口"),
    ),
    (
        Case(
            "润色这段文字，让语气更友好，写入记事本。原文：请在周一前归还钥匙。",
            (6,),
            True,
            False,
            expected=("周一", "钥匙"),
        ),
        ("周二", "罚款", "TXT"),
    ),
    (
        Case(
            "将选区中的话翻译成英文，写入新记事本，并独立新建 TXT 文件",
            (3,),
            True,
            True,
            "展览从周五开始，地点在武汉。",
            ("Wuhan", "Friday"),
        ),
        ("记事本", "TXT"),
    ),
    (
        Case(
            "把选定的这段内容改写为一句邀请，放入记事本，再导出 TXT",
            (2,),
            True,
            True,
            "周六我们在山顶一起看星星。",
            ("周六", "山顶", "星"),
        ),
        ("记事本", "TXT", "周日"),
    ),
    (
        Case(
            "请把选中的段落浓缩成一句话，写入记事本并生成 TXT 副本",
            (4,),
            True,
            True,
            "山村原本没有公交车。后来新修的公路通车了。村民们盼望多年的公交车终于开进了村子。",
            ("公交", "村"),
        ),
        ("盼望多年的", "记事本", "TXT"),
    ),
    (
        Case(
            "先提取选区里的城市和日期，再翻译成英语，放进新记事本，另存一份 TXT",
            (5, 3),
            True,
            True,
            "本次论坛在成都举行，日期是周二。参会者可领取纪念品。",
            ("Chengdu", "Tuesday"),
        ),
        ("souvenir", "gift", "纪念品", "forum"),
    ),
)


def main(cases=CASES):
    from pill_ui import Pill, tk
    import local_llama

    local_llama.ensure_server()
    root = tk.Tk()
    app = Pill(root)
    app.layout(True)
    root.update()
    passed = 0
    try:
        for i, (case, forbidden) in enumerate(cases, 1):
            with TemporaryDirectory() as temp:
                try:
                    steps, text, elapsed = one(app, case, Path(temp))
                    assert not any(s.casefold() in text.casefold() for s in forbidden), text
                    if i == 1:
                        assert len(text) <= 24, text
                    if i == 3:
                        assert not any(c.isdigit() for c in text), text
                    print(i, "PASS", steps, elapsed, "s", text, flush=True)
                    passed += 1
                except Exception as exc:
                    print(i, "FAILED", type(exc).__name__, str(exc)[:240], flush=True)
        print("Verified", passed, "of", len(cases))
        return passed
    finally:
        root.destroy()


if __name__ == "__main__":
    if sys.argv[1:] != ["--isolated"]:
        raise SystemExit("Use --isolated with uninterrupted foreground access.")
    mp.set_executable(str(Path(sys.executable).with_name("pythonw.exe")))
    ensure_dpi_aware()
    sys.exit(int(main() != len(CASES)))
