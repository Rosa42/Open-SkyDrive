"""Standalone viewer, hover for float32 scores. File is built from offline maps only."""

import base64
import json
from io import BytesIO
from lab import HERE, OUT, MAPS, WORDS, cv, np, unit, load, read_json
from plates import ZH, screen
from annotations import QUERIES, CROSS, BOXES
from measure import heat, scoremap


def encode(a):
    return base64.b64encode(a).decode("ascii")


def values(m):
    return encode(m.astype("<f4").tobytes())


def main():
    data = {}
    cases = []
    scores = read_json(OUT / "query.json")
    for i, (word, src, point, key) in enumerate(QUERIES + CROSS):
        for k in [src, key]:
            if k not in data:
                out = BytesIO()
                screen(k, 640).save(out, format="JPEG", quality=86)
                data[k] = encode(out.getvalue())
        case = dict(word=word, label=ZH[WORDS.index(word)], src=src, key=key, pt=point, boxes=BOXES[key][word], maps={})
        for layer in MAPS + ["DINO"]:
            arm = "dino" if layer == "DINO" else "real"
            m, _ = heat(src, layer, point, key, arm)
            s, _ = heat(src, layer, point, src, arm)
            f = load(key, layer, arm)
            tr = load(key, "xy", arm)
            result = scoremap(f, tr, m, case["boxes"])
            if arm == "real" and abs(result["ap"] - scores[i]["layers"][layer]["ap"]) > 0.0001:
                raise ValueError("retrieval changed")
            item = dict(src=values(s), query=values(m), width=m.shape[1], ap=result["ap"], rank=result["best_ranks"])
            if f.shape[-1] == 768:
                t = unit(f) @ load("words", "menu")[WORDS.index(word)]
                item["text"] = values(t)
                item["textAP"] = scoremap(f, tr, t, case["boxes"])["ap"]
            case["maps"][layer] = item
        cases.append(case)
    cmap = (
        cv.applyColorMap(np.arange(256, dtype=np.uint8).reshape(-1, 1), cv.COLORMAP_INFERNO)
        .reshape(256, 3)[:, ::-1]
        .tolist()
    )
    source = (HERE / "viewer.html").read_text(encoding="utf-8")
    result = source.replace(
        "/*DATA*/null", json.dumps(dict(images=data, cases=cases, cmap=cmap), ensure_ascii=False, separators=(",", ":"))
    )
    (OUT / "explore.html").write_text(result, encoding="utf-8")


if __name__ == "__main__":
    main()
