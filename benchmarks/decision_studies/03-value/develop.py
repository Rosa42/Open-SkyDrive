"""Tune on development only. Full search table stays local. Lock before looking at holdout."""
from dataclasses import asdict, replace
from hashlib import sha256
import json
from pathlib import Path

from scenes import DEV, HOLD, build
from value import B, CURRENT, SLOTS, TIMER, Config, run

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[2]
OUT = ROOT / "specs/13-adaptive/research/parallel-studies/out/03-value"
WORK = ROOT / ".scratch/decision-studies/03-value"
FIRST = 64  # 0..63 reserved for unit fixtures on holdout mechanisms
COUNT = 128
LOCKED = ("PREREG.md", "value.py", "scenes.py", "develop.py", "study.py")


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False)+"\n", encoding="utf-8")


def fingerprint():
    return {file: sha256((HERE/file).read_bytes()).hexdigest() for file in LOCKED}


def develop():
    dev = [build(m, i) for m in DEV for i in range(64)]
    rows = []
    def trial(arm, cfg):
        correct = wrong = 0
        for world in dev:
            tr = run(world.frames, world.key, arm, cfg)
            assert len(tr.reviews) == cfg.k + 1
            if tr.send:
                if tr.send[0] in world.truth:
                    correct += 1
                else:
                    wrong += 1
        row = dict(arm=arm, **asdict(cfg), correct=correct, wrong=wrong)
        rows.append(row)
        return row

    candidates = []
    radii = (0, 4, 8, 12, 16, 20, 24, 32, 48, 64)
    events = sum(bool(w.truth) for w in dev)
    def best(options):
        return max((r for r in options if r["wrong"] == 0), key=lambda r: r["correct"])
    for k in (1, 2, 3):
        timer = best(trial(TIMER, Config(k, p, 0, 0, 0)) for p in range(len(SLOTS)))
        current = best(trial(CURRENT, Config(k, timer["phase"], lo, hi, 0, cut))
                       for lo in radii for hi in radii if hi >= lo
                       for cut in ((12, 20, 28) if hi > lo else (24,)))
        cheap = best((current, timer))
        candidates.append(dict(k=k, timer=timer, current=current, winner=cheap["arm"],
                               correct=cheap["correct"]))
        print("development", candidates[-1], flush=True)
    peak = max(c["correct"] for c in candidates)
    choice = next(c for c in candidates if peak-c["correct"] <= 0.02*events)
    cfg = Config(**{name: choice["current"][name] for name in Config.__annotations__})
    forecast = best(trial(B, replace(cfg, pad=p)) for p in (0, 4, 8, 12, 16, 20))
    frozen = dict(development=dict(n=len(dev), events=events, candidates=candidates,
                                   forecast=forecast, trials=len(rows)),
                  holdout=dict(mechanisms=list(HOLD), first=FIRST, count_each=COUNT),
                  baseline=choice["winner"], config=asdict(replace(cfg, pad=forecast["pad"])))
    WORK.mkdir(exist_ok=True, parents=True)
    write_json(WORK / "search.json", rows)
    write_json(WORK / "development.json", frozen)
    print(frozen["config"], "primary", frozen["baseline"], "events", events, "B", forecast["correct"])


if __name__ == "__main__":
    develop()
