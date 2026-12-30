"""Rescore unprompted candidate generators and assert count, assignment and frame invariants."""

from lab import HERE, OUT, read_json, save, digest
from discover import match


def main():
    ann = read_json(HERE.parent / "sonic_spatial/evaluation/labels.json")
    gt = {s + "-" + str(int(r["file"][:-4])): r["objects"] for s, rows in ann.items() for r in rows}
    alt = read_json(OUT / "alternatives.json")
    att = read_json(OUT / "attention.json")
    assert len(gt) == 27 and sum(map(len, gt.values())) == 128
    matched = read_json(OUT / "discovery.json")
    all_methods = {}
    for name in ["cv", "union", "attention"]:
        hits = small = schools = dev = b1 = top8 = num = 0
        for k, labels in gt.items():
            a = att[k] if name == "attention" else alt["frames"][k]
            boxes = a["pred" if name == "attention" else name]
            refs = [o["box"] for o in labels]
            pairs = match(refs, boxes)
            assert len(boxes) <= 32
            assert [list(row) for row in pairs] == a["hits" if name == "attention" else "hits_" + name]
            for i, _, _ in pairs:
                x, y, r, b = refs[i]
                small += (r - x) * (b - y) < 4096
                schools += labels[i]["label"] == "fish"
            hits += len(pairs)
            num += len(boxes)
            top8 += len(match(refs, boxes[:8]))
            if k.startswith("B1-"):
                b1 += len(pairs)
            else:
                dev += len(pairs)
        if name != "attention":
            assert alt["summary"][name] == [hits, 128, num, top8]
        source = att if name == "attention" else alt["frames"]
        single = (
            sum(len(v["hits" if name == "attention" else "hits_cv"]) for k, v in source.items() if k.startswith("R-"))
            if name != "union"
            else None
        )
        all_methods[name] = [dev, b1, hits, num, top8, small, schools, single]
    winner = max((k for k in matched if not k.startswith("YOLO")), key=lambda k: matched[k]["totals"]["dev"][0])
    files = [
        "sonic_spatial/evaluation/labels.json",
        "sonic_spatial/external/results.json",
        "sonic_spatial/regions.py",
        "sonic_temporal/encoder.py",
        "sonic_temporal/delta.py",
        "arena_edge/layers/early.py",
    ]
    save(
        "audit.json",
        dict(
            fields=["dev", "B1", "hits", "boxes", "top8", "small", "schools", "individual_fish"],
            methods=all_methods,
            dev_best_grid=winner,
            dependencies={f: digest((HERE.parent / f).read_bytes()) for f in files},
        ),
    )
    print(winner, all_methods)


if __name__ == "__main__":
    main()
