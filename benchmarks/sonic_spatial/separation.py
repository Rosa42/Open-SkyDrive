"""Harder comparisons. Use every automatic proposal, score a subset only after grouping."""

from collections import Counter
import json


from capture_maps import RESULTS, load
from regions import clusters
from tower import region


def run():
    data = json.loads((RESULTS / "evaluation.json").read_text(encoding="utf8"))
    summary = {}
    for mode in ["main", "native"]:
        for row in data["rows"]:
            scene = row["key"].split("-")[0]
            f, tr = load(row["key"], mode)
            boxes = [o["box"] for o in row["auto"]]
            matched = row["matched"][mode]
            for name in ["RGB", "P", "L1", "L2", "L4", "L8", "L12", "L16", "Pool", "Slots", "LM", "Global"]:
                v = region(f, name, boxes, tr)
                groups = clusters(v)
                scores = (v @ v.T).round(6)
                buckets = [scene] + (["dev"] if scene != "B1" else [])
                for target in buckets:
                    count = summary.setdefault(mode + "_" + name, {}).setdefault(target, Counter())
                    for i, a in enumerate(matched):
                        j = a["index"]
                        positives = []
                        negatives = []
                        for k, b in enumerate(matched):
                            if i == k:
                                continue
                            l = b["index"]
                            same = a["label"] == b["label"]
                            (positives if same else negatives).append(scores[j, l])
                            if i < k:
                                count["pos" if same else "neg"] += 1
                                if groups[j] == groups[l]:
                                    count["tp" if same else "fp"] += 1
                        if positives and negatives:
                            count["queries"] += 1
                            count["win"] += int(max(positives) > max(negatives))
                            count["ties"] += int(max(positives) == max(negatives))
    (RESULTS / "separation.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf8")
    for name, groups in summary.items():
        print(name, groups["dev"])


if __name__ == "__main__":
    run()
