"""Freeze OSWorld schedules from the pinned upstream tree. Never expose these to the policy."""

from argparse import ArgumentParser
from collections import Counter
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "osworld-perception"))
from check_cards import REV, TASK_SHA, read, tasks  # noqa: E402

PILOT = "offline-small"
SNAPSHOT = Path(__file__).with_name("verified-schedule.json")


def eligible(card):
    # Filter on environment dependencies only. Never look at goal wording,
    # initial pixels, expected answers, private action traces or policy output.
    return (
        not card.get("proxy")
        and not card.get("fixed_ip")
        and all(
            s["type"] in {"launch", "activate_window", "execute", "command", "sleep", "open"}
            for s in card.get("config", ())
        )
        and "http" not in json.dumps([card.get("config"), card.get("evaluator")]).lower()
    )


def schedules(repo):
    manifest, small = (json.loads(raw) for raw in read(repo, ["test_nogdrive", "test_small"]))
    full = tasks(manifest)
    subset = {f"{group}/{item}" for group, ids in small.items() for item in ids}
    cards = {}
    for name, blob in zip(full, read(repo, ["examples/" + n for n in full]), strict=True):
        card = json.loads(blob)
        if name.split("/")[1] != card["id"]:
            raise ValueError("task mismatch")
        cards[name] = card
    pilot = [name for name in full if name in subset and eligible(cards[name])]
    report = dict(
        revision=REV,
        upstream="https://github.com/xlang-ai/OSWorld",
        full_sha256=TASK_SHA,
        full_domains=dict(Counter(n.split("/")[0] for n in full)),
        full_count=len(full),
        small_count=len(subset),
        small_in_full=len(subset.intersection(full)),
        pilot=pilot,
        pilot_sha256=sha256("\n".join(pilot).encode()).hexdigest(),
        excluded_from_small=sorted(subset.difference(full)),
    )
    return report, cards


def frozen(repo):
    if subprocess.check_output(
        ["git", "-C", str(repo), "rev-parse", "HEAD"]
    ).decode().strip() != REV or subprocess.check_output(
        [
            "git",
            "-C",
            str(repo),
            "status",
            "--porcelain",
            "--untracked-files=all",
            "--",
            "desktop_env",
            "evaluation_examples",
        ]
    ):
        raise ValueError("expected clean pinned DesktopEnv and definitions")
    report, cards = schedules(repo)
    if report != json.loads(SNAPSHOT.read_bytes()):
        raise ValueError("upstream schedule changed")
    return report, cards


if __name__ == "__main__":
    parser = ArgumentParser(description=__doc__)
    parser.add_argument("repo", type=Path)
    parser.add_argument("--write", type=Path)
    args = parser.parse_args()
    if args.write:
        report, _ = schedules(args.repo)
        with args.write.open("x", encoding="utf8") as f:
            json.dump(report, f, indent=2)
            f.write("\n")
    else:
        report, _ = frozen(args.repo)
    print(json.dumps(report, indent=2))
