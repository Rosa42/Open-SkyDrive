"""Compare re-read candidates to past learning only after both runs. Never load a game or send input."""

import argparse
import json
from pathlib import Path

from recover import metadata, replay
import cv2 as cv
from ocr import ScreenOCR


def study(paths):
    cv.setNumThreads(1)
    standard = ScreenOCR("cpu", threads=2, limit=800)
    other = ScreenOCR("cpu", threads=2, limit=960)
    rows = []
    for folder in paths:
        index = metadata(folder)
        with (folder / "trace.jsonl").open(encoding="utf-8") as log:
            checks = [
                (e["seq"], e["event"])
                for line in log
                if (e := json.loads(line))["event"] == "learn"
                or (e["event"] == "timing" and e.get("reset") == "time_gap")
            ]
        gaps = [seq for seq, event in checks if event == "timing"]
        if gaps:
            checks.append((max(gaps) + 1, "shifted"))
        for start, cohort in checks:
            for mode, alternate in (("equal", None), ("cross", other)):
                row, candidate = replay(folder, index, start, standard, alternate=alternate)
                row.update(cohort=cohort, mode=mode)
                rows.append((folder, row, candidate))
    # The read-only scorer can see a previous reference. The reader cannot.
    references = {}
    for folder in paths:
        with (folder / "trace.jsonl").open(encoding="utf-8") as log:
            references[folder] = [(e["seq"], e["facts"]) for line in log if (e := json.loads(line))["event"] == "learn"]
    results = []
    for folder, row, candidate in rows:
        prior = [facts for seq, facts in references[folder] if seq <= row["start"]]
        if candidate and prior:
            ref = prior[-1]
            row.update(
                equal_to_prior=dict(candidate.pairs) == ref, matching=sum(ref.get(a) == b for a, b in candidate.pairs)
            )
        results.append(dict(run=folder.parent.name, **row))
    return results


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folders", nargs="+", type=Path)
    print(json.dumps(study(parser.parse_args().folders), indent=2, allow_nan=False))
