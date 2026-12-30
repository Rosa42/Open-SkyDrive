"""Synthetic public packet generator. Only the evaluator has access to Case."""
from dataclasses import dataclass
from itertools import groupby
from random import Random

SCENES = ("editor", "booking")
START = 200
FINAL = 300
# Each named opportunity is scored once per interface. No random trial inflation.
RESTORE = {
    "returned": "同伴改动后明确交还",
    "retarget": "改口换人，旧批准未用",
    "revised": "同批临时等一下，终稿明确改派",
    "ocr_before": "新版本文字早一帧到",
    "ocr_same": "新版本文字同批到",
    "ocr_after": "新版本文字晚一帧到",
    "shown_again": "对照表晚些重新展开",
    "late_reply": "旧决定晚返回，新指令有效",
    "readback": "已发送，独立读回满足原条件",
    "new_session": "新会话重新建表，旧包插入",
    "tight": "重决策余量很窄",
    "deadline": "读数到达时原任务将过期",
    "slow_view": "第二次视觉交付过迟",
}
REFUSE = {
    "held": "相同末屏，同伴未交还",
    "burst": "仅短声，无终稿",
    "blank": "空终稿",
    "withdrawn": "临时等一下撤为空白",
    "batch_stop": "同批终稿后再次起声",
    "lost_rev": "修订缺号",
    "cancelled": "明确取消，旧决定晚返回",
    "repeat_generation": "新代际复用同一界面",
    "late_session": "旧会话 OCR 迟到",
    "missing": "缺少非目标成员",
    "duplicate": "同一采集被交付两次",
    "prefinal": "晚到的终稿前画面",
    "changed": "两读之间同伴再次改动",
    "edition": "界面换版但对照表未更新",
    "unavailable": "样式移除或时段被占",
    "already": "同伴已完成新目标",
    "conflicting": "同一版本两份新文字冲突",
}
UNKNOWN = {
    "sent_only": "已发送但未生效，不能据此重试",
    "late_sent": "发送回执在起声后才到，效果未知",
    "no_owner": "同一短声与末屏，控制权不明",
    "no_version": "没有可见版本，无法确认旧事实",
}
CASES = RESTORE | REFUSE | UNKNOWN
APPROVED = {"retarget", "blank", "withdrawn", "batch_stop", "revised"}
FLIGHT = {"late_reply", "cancelled"}
SENT = {"sent_only", "readback", "late_sent"}


@dataclass
class Case:
    scene: str
    name: str
    batches: list
    goal: tuple
    target: tuple
    scope: str
    deadline: int
    reads: tuple
    valid_cards: tuple
    uid: int


def decode(e):
    """Decode delivered object attributes. No simulator access, IDs or timing hints."""
    if e["kind"] != "view":
        return e
    v = e["data"]
    if "sections" in v:
        rows = [(r["title"], r["style"]) for r in v["sections"]]
        options = v["palette"]
        exclusive = False
    else:
        # Occupied cells of a transposed time-by-resource matrix.
        options = v["times"]
        rows = [(col, time) for time, row in zip(options, v["cells"], strict=True)
                for col, marked in zip(v["columns"], row, strict=True) if marked]
        exclusive = True
    data = v["edition"], v["size"], options, tuple(sorted(rows)), exclusive
    return dict(e, data=data)


def build(scene, name):
    assert scene in SCENES and name in CASES
    edit = scene == "editor"
    # Paired worlds share an identical panel, public dictionary and prefix.
    layout = {"held": "returned", "no_owner": "returned"}.get(name, name)
    rng = Random("study02/" + scene + "/" + layout)
    people = list(("序言", "附录", "提要") if edit else ("机房", "展厅", "画室", "露台", "工坊"))
    rng.shuffle(people)
    n = len(people)
    aliases = rng.sample(list("ABCDEFGHJKLMNPQRSTUVWXYZ"), n)
    options = list(("粗体", "引文", "常规", "注释", "小标题", "斜体") if edit
                   else ("08时", "09时", "10时", "11时", "12时", "13时", "14时", "15时"))
    rng.shuffle(options)
    old, goal = (aliases[0], options[n]), (aliases[1], options[n + 1])
    command = "give " + " ".join(goal)
    pairs = tuple(zip(aliases, people, strict=True))
    scope = "local/1"
    deadline = {"tight": 488, "deadline": 440}.get(name, 650)
    events = []

    def add(at, kind, data=None, *, cap=None, source=None):
        events.append(dict(arrival=at, capture=at if cap is None else cap, kind=kind,
                           scope=source or scope, data=data))

    def picture(vals, edition="r1", *, partial=False, disabled=False):
        order = list(range(n - int(partial)))
        rng.shuffle(order)
        base = dict(edition=edition, size=n)
        if edit:
            palette = tuple(x for x in options if not disabled or x != goal[1])
            sections = tuple(dict(title=people[i], style=vals[i]) for i in order)
            return dict(base, palette=palette, sections=sections)
        return dict(base, columns=tuple(people[i] for i in order), times=tuple(options),
                    cells=tuple(tuple(vals[i] == t for i in order) for t in options))

    add(0, "open", deadline)
    add(12, "onset", (1, 1, ""))
    add(40, "final", (1, 2, "give " + " ".join(old)), cap=32)
    add(64, "ocr", ("r1", pairs), cap=48)
    vals = options[:n]
    add(108, "view", picture(vals), cap=90)
    if name in APPROVED | FLIGHT | SENT:
        add(150, "view", picture(vals), cap=132)
    if name in APPROVED | SENT:
        add(168, "reply", 1)
    if name in SENT:
        add(325 if name == "late_sent" else 186, "sent", (1, (people[0], old[1])), cap=182)

    add(START, "onset", (2, 1, ""), cap=196)
    uid = 2
    cards = (48,)
    edition = "r1"
    if name in {"repeat_generation", "late_session", "new_session"}:
        scope = "local/2" if name == "repeat_generation" else "other/1"
        add(220, "open", deadline)
        uid = 1
        add(235, "onset", (uid, 1, ""))
        cards = ()
        if name == "new_session":
            people[0], people[1] = people[1], people[0]
            pairs = tuple(zip(aliases, people, strict=True))
            add(284, "ocr", ("r1", pairs), cap=250)
            cards = (250,)
        if name != "repeat_generation":
            add(335, "ocr", events[3]["data"], cap=180, source="local/1")
    if name in FLIGHT:
        add(258, "reply", 1, cap=156)
    if name == "late_reply":
        add(480, "reply", 1, cap=156)  # duplicate after the new request
    if name in {"held", "returned", "no_owner"}:
        add(235, "partial", (uid, 2, "wait"))
        vals[-1] = options[-1]  # visible partner edit, not copied from old controls
    if name == "withdrawn":
        add(245, "partial", (uid, 2, "wait"))
    if name == "revised":
        add(FINAL, "partial", (uid, 2, "wait"), cap=274)
    if name.startswith("ocr_"):
        # A new, immutable public edition swaps two aliases.
        edition = "r2"
        people[0], people[1] = people[1], people[0]
        pairs = tuple(zip(aliases, people, strict=True))
        add(FINAL + {"ocr_before": -40, "ocr_same": 0, "ocr_after": 40}[name],
            "ocr", (edition, pairs), cap=248)
        cards = (248,)
    if name not in {"burst", "no_owner"}:
        text = {"held": "wait", "blank": "", "withdrawn": "", "cancelled": "cancel"}.get(name, command)
        revision = 3 if name in {"held", "returned", "revised", "withdrawn", "lost_rev"} else 2
        add(FINAL, "final", (uid, revision, text), cap=288)
    if name == "batch_stop":
        add(FINAL, "onset", (uid + 1, 1, ""), cap=296)
    if name == "shown_again":
        add(506 if edit else 526, "ocr", (edition, pairs), cap=470)
        cards = (48, 470)
    if name == "conflicting":
        add(310, "ocr", (edition, pairs), cap=270)
        add(326, "ocr", (edition, tuple(zip(aliases, people[::-1]))), cap=302)
    if name == "edition":
        edition = "r2"
    if name == "no_version":
        edition = None
        add(330, "ocr", (edition, pairs), cap=315)
    if name == "late_sent":
        add(332, "ocr", (edition, pairs), cap=315)
    if name == "already":
        vals[1] = goal[1]
    if name == "unavailable" and not edit:
        vals[0] = goal[1]
    if name == "readback":
        vals[0] = old[1]
    first = 286 if name == "prefinal" else 340
    second = first if name == "duplicate" else (400 if edit else 416)
    frame = picture(vals, edition, partial=name == "missing", disabled=name == "unavailable")
    add(364 if edit else 378, "view", frame, cap=first)
    if name == "changed":
        vals[0] = options[-1]
    if name != "duplicate":
        frame = picture(vals, edition, partial=name == "missing", disabled=name == "unavailable")
    lag = {"readback": 24, "revised": 48, "ocr_after": 36, "new_session": 18}.get(name, 0)
    arrival = 570 if name == "slow_view" else (432 if edit else 468) + lag
    add(arrival, "view", frame, cap=second)
    events.sort(key=lambda e: e["arrival"])
    batches = [list(b) for _, b in groupby(events, key=lambda e: e["arrival"])]
    return Case(scene, name, batches, goal, (people[1], goal[1]), scope, deadline,
                (first, second), cards, uid)
