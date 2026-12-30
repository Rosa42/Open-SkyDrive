"""Score candidate lists against partial visual annotations. Python standard library only.

Usage: python score.py annotations.json predictions.json score.json
The order of predictions defines rank. Geometry and strict label hits use
separate one-to-one maximum-cardinality assignments for each frame and K.
Missing frames count as misses. Unannotated candidates cannot establish precision.
"""

import argparse
import json
import re
from pathlib import Path

TOP_K = (8, 16, 32)
THRESHOLD = 0.5


def _index(data, *, truth):
    if not isinstance(data, dict) or not isinstance(data.get("frames"), list):
        raise ValueError("expected a frames array")
    index = {}
    for frame in data["frames"]:
        name = frame.get("file") if isinstance(frame, dict) else None
        if not isinstance(name, str) or not re.fullmatch(r"[a-zA-Z0-9_-]+/[0-9]{5}\.jpg", name):
            raise ValueError(f"invalid frame filename: {name!r}")
        if name in index:
            raise ValueError(f"duplicate frame: {name}")
        digest = frame.get("sha256")
        if not isinstance(digest, str) or not re.fullmatch("[0-9a-fA-F]{64}", digest):
            raise ValueError(f"invalid sha256: {name}")
        objects = frame.get("objects")
        if not isinstance(objects, list):
            raise ValueError(f"expected an objects array: {name}")
        seen = set()
        for obj in objects:
            box = obj.get("box") if isinstance(obj, dict) else None
            if (
                not isinstance(box, list)
                or len(box) != 4
                or not all(type(v) in (int, float) for v in box)
                or not (0 <= box[0] < box[2] <= 1280 and 0 <= box[1] < box[3] <= 800)
            ):
                raise ValueError(f"invalid 1280x800 XYXY box in {name}: {box!r}")
            label = obj.get("label")
            if (label is not None and not isinstance(label, str)) or (truth and not (label or "").strip()):
                raise ValueError(f"invalid label: {name}")
            if truth:
                ident = obj.get("id")
                if not isinstance(ident, str) or not ident.strip() or ident in seen:
                    raise ValueError(f"missing or duplicate object id: {name}")
                seen.add(ident)
        index[name] = frame
    return index


def _iou(a, b):
    width = max(0, min(a[2], b[2]) - max(a[0], b[0]))
    height = max(0, min(a[3], b[3]) - max(a[1], b[1]))
    inter = width * height
    union = (a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter
    return inter / union if union else 0.0


def _match(edges, k, strict):
    # Augmenting paths let an earlier target switch to a different candidate
    # when its first choice is the only possible hit for a later target.
    owner = {}

    def assign(i, used):
        for j, same_label in edges[i]:
            if j >= k or j in used or (strict and not same_label):
                continue
            used.add(j)
            if j not in owner or assign(owner[j], used):
                owner[j] = i
                return True
        return False

    for i in range(len(edges)):
        assign(i, set())
    return {i: j for j, i in owner.items()}


def _counts():
    return {"total": 0, "geometry_hits": 0, "strict_hits": 0}


def _detail(predictions, overlaps, rank):
    if rank is None:
        return None
    obj = predictions[rank]
    return {"rank": rank + 1, "box": obj["box"], "label": obj.get("label"), "iou": overlaps[rank]}


def score(annotations, predictions):
    gold = _index(annotations, truth=True)
    predicted = _index(predictions, truth=False)
    if not any(f["objects"] for f in gold.values()):
        raise ValueError("annotations contain no objects")
    stats = {str(k): {"overall": _counts(), "by_scene": {}, "by_label": {}} for k in TOP_K}
    details = []
    for name, frame in gold.items():
        if name in predicted and frame["sha256"].lower() != predicted[name]["sha256"].lower():
            raise ValueError(f"sha256 mismatch: {name}")
        targets = frame["objects"]
        candidates = predicted.get(name, {}).get("objects", [])[: TOP_K[-1]]
        overlaps = [[_iou(t["box"], p["box"]) for p in candidates] for t in targets]
        edges = []
        for target, row in zip(targets, overlaps):
            # Prefer higher overlap, then earlier input rank. The final objective
            # is number of matches, not total IoU. No label synonyms are used.
            order = sorted(range(len(row)), key=row.__getitem__, reverse=True)
            edges.append(
                [
                    (j, target["label"].casefold() == (candidates[j].get("label") or "").casefold())
                    for j in order
                    if row[j] >= THRESHOLD
                ]
            )
        for k in TOP_K:
            group = stats[str(k)]
            geo = _match(edges, k, strict=False)
            strict = _match(edges, k, strict=True)
            for i, target in enumerate(targets):
                for counts in (
                    group["overall"],
                    group["by_scene"].setdefault(name.split("/")[0], _counts()),
                    group["by_label"].setdefault(target["label"], _counts()),
                ):
                    counts["total"] += 1
                    counts["geometry_hits"] += int(i in geo)
                    counts["strict_hits"] += int(i in strict)
                if k == TOP_K[-1]:
                    details.append(
                        {
                            "file": name,
                            "id": target["id"],
                            "label": target["label"],
                            "box": target["box"],
                            "geometry": _detail(candidates, overlaps[i], geo.get(i)),
                            "strict": _detail(candidates, overlaps[i], strict.get(i)),
                        }
                    )
    for group in stats.values():
        for counts in (group["overall"], *group["by_scene"].values(), *group["by_label"].values()):
            for kind in ("geometry", "strict"):
                counts[kind + "_recall"] = counts[kind + "_hits"] / counts["total"]
    return {
        "iou_threshold": THRESHOLD,
        "annotated_frames": len(gold),
        "prediction_frames": len(predicted),
        "missing_frames": sorted(gold.keys() - predicted.keys()),
        "ignored_frames": len(predicted.keys() - gold.keys()),
        "top_k": stats,
        "details_top32": details,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("annotations", type=Path)
    parser.add_argument("predictions", type=Path)
    parser.add_argument("output", type=Path)
    args = parser.parse_args()
    if args.output.resolve() in (args.annotations.resolve(), args.predictions.resolve()):
        parser.error("use a separate score output file")
    try:
        result = score(
            json.loads(args.annotations.read_text(encoding="utf-8-sig")),
            json.loads(args.predictions.read_text(encoding="utf-8-sig")),
        )
        args.output.write_text(
            json.dumps(result, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf8"
        )
    except (OSError, ValueError) as error:
        parser.error(str(error))


if __name__ == "__main__":
    main()
