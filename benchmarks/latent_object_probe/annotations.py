"""Manual XYXY annotations for diagnostic scoring only, never imported by discovery inference."""

from lab import HERE, read_json, FRAMES, digest

COMMON = {
    "hud": [[380, 131, 414, 152]],
    "button": [[1060, 688, 1128, 756], [1150, 688, 1219, 756]],
    "heart": [[1040, 129, 1130, 154]],
    "clock": [[1165, 111, 1230, 171]],
    "mountain": [[313, 280, 493, 406]],
}


def fish(*pts):
    return [[x - 15, y - 8, x + 16, y + 9] for x, y in pts]


R0 = {
    **COMMON,
    "fish": fish((1022, 495), (1056, 496), (1089, 499), (531, 482), (558, 481), (585, 488)),
    "penguin": [[182, 526, 236, 577]],
    "ice platform": [[29, 568, 500, 782], [613, 582, 984, 782], [1116, 611, 1250, 782]],
    "text": [[410, 212, 866, 238]],
}
R5 = {
    **COMMON,
    "fish": fish((836, 318), (894, 313), (953, 327)),
    "penguin": [[406, 456, 462, 513]],
    "ice platform": [[480, 563, 760, 782], [1036, 409, 1251, 782], [29, 533, 87, 782]],
    "icicle": [[566, 98, 704, 184]],
    "text": [[477, 209, 800, 236]],
    "mountain": [[245, 305, 415, 440]],
}
R4 = {
    **COMMON,
    "fish": fish((556, 454), (602, 450), (648, 451), (1181, 456)),
    "penguin": [[181, 525, 236, 578]],
    "ice platform": [[29, 568, 501, 782], [706, 535, 1068, 782]],
    "icicle": [[817, 98, 953, 184]],
    "text": [[423, 210, 857, 238]],
}
BOXES = {
    "R-0": R0,
    "R-0x": {**R0, "decoy": fish((340, 392), (865, 536), (741, 298))},
    "R-523": R5,
    "R-477": R4,
    "A1-235": {
        "cup": [[244, 267, 344, 389], [591, 371, 690, 489], [934, 369, 1035, 489]],
        "ball": [[274, 441, 316, 483]],
        "text": [[598, 83, 713, 110]],
    },
    "A1-0": {
        "cup": [[535, 219, 591, 289], [609, 174, 663, 240], [688, 219, 742, 289]],
        "ball": [[627, 265, 652, 291]],
        "button": [[350, 526, 930, 580]],
        "text": [[388, 375, 917, 508]],
    },
    "A2-385": {
        **COMMON,
        "fish": fish((531, 487), (558, 477), (586, 480), (1022, 497), (1055, 488), (1088, 495)),
        "penguin": [[215, 528, 271, 578]],
        "ice platform": R0["ice platform"],
        "text": [[456, 209, 827, 236]],
    },
    "E3-180": {
        "card": [[787, 220, 1087, 338], [724, 387, 1023, 505], [397, 554, 697, 673]],
        "text": [[876, 276, 996, 300], [794, 440, 957, 469], [512, 611, 588, 637], [506, 118, 773, 157]],
    },
    "E3-252": {"card": [[837, 220, 1137, 338], [560, 387, 859, 505], [593, 554, 893, 673]]},
    "B3-308": {
        "button": [[376, 652, 538, 766], [559, 652, 721, 766], [742, 652, 904, 766]],
        "cat": [[328, 512, 523, 580]],
        "text": [[600, 157, 677, 196]],
    },
}
# Named object, source, query pixel, comparison frame. Query has no category input.
QUERIES = [
    ("fish", "R-0", (1021, 495), "R-523"),
    ("penguin", "R-0", (215, 547), "R-523"),
    ("ice platform", "R-0", (323, 626), "R-523"),
    ("icicle", "R-477", (884, 131), "R-523"),
    ("cup", "A1-235", (280, 331), "A1-0"),
    ("ball", "A1-235", (295, 459), "A1-0"),
    ("card", "E3-180", (812, 239), "E3-252"),
    ("button", "R-0", (1092, 721), "B3-308"),
    ("text", "R-0", (565, 223), "E3-180"),
]
# Independent recording as source for the transfer test.
CROSS = [
    ("fish", "A2-385", (1021, 497), "R-477"),
    ("fish", "A2-385", (1021, 497), "R-523"),
    ("penguin", "A2-385", (247, 551), "R-523"),
    ("ice platform", "A2-385", (323, 626), "R-523"),
    ("fish", "R-0", (1021, 495), "R-0x"),
]


def prior():
    data = read_json(HERE.parent / "sonic_spatial/evaluation/labels.json")
    records = {}
    for task, rows in data.items():
        for row in rows:
            if digest((FRAMES / task / row["file"]).read_bytes()) != row["sha256"]:
                raise RuntimeError(row["file"])
            records[task + "-" + str(int(row["file"][:-4]))] = row["objects"]
    return records
