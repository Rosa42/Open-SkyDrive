"""One isolated OSWorld-Verified recorder check. No model, skill lookup or training."""

from argparse import ArgumentParser
from contextlib import redirect_stderr, redirect_stdout
from hashlib import file_digest, sha256
import json
import logging
from math import isfinite
import os
from pathlib import Path
import re
import sys
import time

from .pilot.plan import canonical, opaque, require
from .pilot.receipts import verify_guest_events

STUDY = Path("benchmarks/decision_studies/osworld-verified")
HERE = Path(__file__).resolve().parents[2]
TASK = "chrome/bb5e4c0d-f964-439c-97b6-bdb9747de3f4"
UPSTREAM = "ecd798ee4e88f66c1ed6e9fe73b885b05aaf3a42"
SCHEDULE = "25d7544fa50b9c8219875baa8a883420be7476c76309ad3d047d0482f6b0a57c"
IMAGE = "6bf667a852b3c307f61d9f09c42559351f45e0607e428b4997becf534cf4d313"
ACTIONS = ({"action": "wait"}, {"action": "key", "keys": ["esc"]}, {"action": "wait"}, {"action": "done"})
FIND = ({"action": "wait"}, {"action": "key", "keys": ["ctrl", "f"]}, *ACTIONS)
PAD = ({"action": "click", "x": 960, "y": 540}, {"action": "wait"}, {"action": "done"})
CONTROLS = {"static": ACTIONS, "find": FIND, "pad": PAD}


def checksum(path):
    with path.open("rb") as stream:
        return file_digest(stream, "sha256").hexdigest()


def verify(folder):
    """Recompute from the durable journal and the host's independent step observations."""
    raw = (folder / "events.jsonl").read_bytes()
    document = (folder / "host.json").read_bytes()
    host = json.loads(document)
    require(document == (canonical(host) + "\n").encode(), "unexpected host encoding")
    variant = host.pop("variant", "static")
    require(variant in CONTROLS, "unknown control")
    actions = CONTROLS[variant]
    fixture = variant == "pad"
    require(
        set(host)
        == {
            "task",
            "upstream",
            "schedule",
            "image",
            "adapter",
            "provider",
            "elapsed_s",
            "boot_seconds",
            "cleaned",
            "episode",
            "before",
            "after",
            "journal_sha256",
        },
        "unexpected host fields",
    )
    require(host["schedule"] == SCHEDULE and host["image"] == IMAGE, "wrong schedule or image")
    for field in ("adapter", "provider"):
        require(type(host[field]) is str and re.fullmatch(r"[0-9a-f]{64}", host[field]), "invalid code digest")
    events = [json.loads(line) for line in raw.splitlines()]
    require(raw == b"".join((canonical(e) + "\n").encode() for e in events), "broken journal")
    require(sha256(raw).hexdigest() == host["journal_sha256"], "journal changed")
    require(host["upstream"] == UPSTREAM and host["task"] == (None if fixture else TASK), "wrong task")
    boots = host["boot_seconds"]
    require(host["cleaned"] is True and type(boots) is list and len(boots) == 1, "guest cleanup or boot")
    for seconds in [boots[0], host["elapsed_s"]]:
        require(type(seconds) in (int, float) and isfinite(seconds) and seconds > 0, "bad duration")
    require(boots[0] <= host["elapsed_s"], "impossible timing")
    row = host["episode"]
    fields = {"id", "status", "steps", "truncated", "reward"}
    require(set(row) == (fields | {"color", "title"} if fixture else fields), "unexpected episode fields")
    if fixture:
        require(
            row["id"] == "gtk-pad" and row["status"] == "fixture" and row["reward"] is None,
            "no benchmark score for the control",
        )
        require(row["color"] is True and row["title"] is True, "missing verified pad change")
    else:
        require(row["id"] == TASK.split("/")[1] and row["status"] == "scored", "incomplete episode")
        require(type(row["reward"]) in (int, float) and 0 <= row["reward"] <= 1, "invalid reward")
    require(type(row["steps"]) is int and row["steps"] == len(actions) and row["truncated"] is False, "partial episode")
    before, after = host["before"], host["after"]
    require(len(before) == len(after) == len(actions) and all(map(opaque, before + after)), "frames")
    require(before[1:] == after[:-1], "disconnected frames")
    decisions = [
        dict(
            seq=i + 1,
            action=a["action"],
            choice="script",
            frame=before[i],
            after=after[i],
            delivery="confirmed" if a["action"] in ("key", "click") else "none",
        )
        for i, a in enumerate(actions)
    ]
    verify_guest_events({"decisions": decisions}, {"first_frame": before[0], "guest_events": events})
    summary = dict(
        steps=row["steps"],
        events=len(events),
        confirmed=sum(e["stage"] == "confirmed" for e in events),
        observed=len(after),
        changed=sum(a != b for a, b in zip(before, after, strict=True)),
        reward=row["reward"],
        cleaned=True,
    )
    if variant == "find":
        # Compare the frames after each settling wait. This is a pixel check only.
        summary.update(
            open_changed=after[0] != after[2],
            close_changed=after[2] != after[4],
            restored=after[0] != after[2] and after[0] == after[4],
        )
    if fixture:
        require(before[0] != after[-1], "unchanged positive control")
        summary.update(fixture="gtk-pad")
    return summary


def ensure_idle(*, owned_guest=None):
    """Conservative preflight for the shared Windows lab. Never signal another process."""
    import psutil

    if owned_guest is not None and owned_guest.poll() is not None:
        raise SystemExit("paused: owned guest stopped")
    for proc in psutil.process_iter(["pid", "name", "cmdline"]):
        name = (proc.info["name"] or "").lower()
        if owned_guest is not None and proc.pid == owned_guest.pid and name.startswith("qemu-system"):
            continue
        if name.startswith(("qemu-system", "vmware-vmx", "virtualboxvm", "vboxheadless", "aria2c")):
            raise SystemExit("paused: guest or download active")
        if name.startswith("python") and proc.pid not in {os.getpid(), os.getppid()}:
            cmd = " ".join(proc.info["cmdline"] or []).lower()
            if "csa.exe" not in cmd and "opencodego\\bridge.py" not in cmd:
                raise SystemExit("paused: another Python job")
    if any(c.laddr.port == 18084 and c.status == psutil.CONN_ESTABLISHED for c in psutil.net_connections("tcp")):
        raise SystemExit("paused: local model busy")


def capture(adapter, env, card, folder, actions, guest):
    before, after = [], []
    step = env.step

    def digest(png):
        return sha256(png).hexdigest()[:32]

    def observe(*args, **kwargs):
        result = step(*args, **kwargs)
        after.append(digest(adapter._png(result[0])))
        return result

    def decide(_instruction, png, history):
        require(history == list(actions[: len(before)]), "unexpected prior actions")
        before.append(digest(png))
        action = actions[len(before) - 1]
        if actions is FIND and action["action"] == "wait" and history:
            time.sleep(1)
        return action

    with (folder / "events.jsonl").open("xb") as journal:

        def record(event):
            require(set(event) == {"seq", "action", "frame", "stage"} and opaque(event["frame"]), "unsafe event")
            require(type(event["seq"]) is int and 1 <= event["seq"] <= len(actions), "invalid step")
            require(event["action"] == actions[event["seq"] - 1]["action"], "unexpected action")
            require(
                event["stage"] in ("prepared", "dispatching", "confirmed", "observed", "pending", "not_sent"),
                "unexpected stage",
            )
            journal.write((canonical(event) + "\n").encode())
            journal.flush()
            os.fsync(journal.fileno())

        env.step = observe
        try:
            if actions is PAD:
                from .guest_signal import START, trial

                row, starts, ends = trial(guest, adapter, env, actions, record, digest, START)
                require(ends == after, "step observation mismatch")
                before.extend(starts)
            else:
                # Some upstream evaluators use print() even when logging is disabled.
                with open(os.devnull, "w") as quiet, redirect_stdout(quiet), redirect_stderr(quiet):
                    row = adapter.episode(env, card, decide, record_step=record)
        finally:
            env.step = step
    return dict(episode=row, before=before, after=after, journal_sha256=checksum(folder / "events.jsonl"))


def run(runtime, repo, lab, folder, variant):
    ensure_idle()
    require(not os.getenv("OSWORLD_VM_SECRET_MOUNTS"), "no secret mounts")
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"):
        os.environ.pop(key, None)
    os.environ.update(NO_PROXY="127.0.0.1,localhost", PYGAME_HIDE_SUPPORT_PROMPT="1")
    logging.disable(logging.CRITICAL)
    sys.path[:0] = [str(HERE / STUDY), str(runtime / STUDY)]
    import verified_adapter as adapter

    # Schedules and the provider belong to the host checkout, the recorder to the PM checkout.
    sys.path.insert(0, str(runtime / STUDY))
    import qemu_guest as qemu
    import verified_schedule as schedule

    for module, root in [(adapter, HERE), (schedule, runtime), (qemu, runtime)]:
        require(Path(module.__file__).resolve() == root / STUDY / (module.__name__ + ".py"), "wrong module")
    plan, cards = schedule.frozen(repo)
    require(
        schedule.REV == UPSTREAM and plan["pilot_sha256"] == SCHEDULE and plan["pilot"][0] == TASK, "schedule drift"
    )
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from desktop_env.desktop_env import DesktopEnv

    require(
        Path(sys.modules[DesktopEnv.__module__].__file__).resolve() == repo / "desktop_env/desktop_env.py",
        "unexpected DesktopEnv",
    )

    class SingleBoot(qemu.Guest):
        def start_emulator(self, vm, headless, os_type):
            require(self.boots == 0, "no setup retries in this probe")
            ensure_idle()
            super().start_emulator(vm, headless, os_type)

    guest = SingleBoot(lab)
    print("Checking frozen base image", flush=True)
    require(guest.identity["image"] == IMAGE == checksum(guest.base), "base image drift")
    ensure_idle()
    folder.mkdir(exist_ok=False)
    start = time.monotonic()
    env = None
    try:
        env = qemu.make_env(DesktopEnv, guest, folder / "cache")
        adapter._check_env(env)
        adapter._png(env._get_obs())
        print("Running isolated recorder", variant, flush=True)
        task = None if variant == "pad" else TASK
        result = capture(adapter, env, cards.get(task), folder, CONTROLS[variant], guest)
    finally:
        try:
            if env is not None:
                env.close()
        finally:
            guest.stop_emulator(guest.base)
    result.update(
        variant=variant,
        task=task,
        upstream=schedule.REV,
        schedule=plan["pilot_sha256"],
        image=guest.identity["image"],
        adapter=checksum(Path(adapter.__file__)),
        provider=checksum(Path(qemu.__file__)),
        elapsed_s=round(time.monotonic() - start, 2),
        boot_seconds=guest.boot_seconds,
        cleaned=guest.cleaned and guest.proc is None,
    )
    with (folder / "host.json").open("xb") as dst:
        dst.write((canonical(result) + "\n").encode())
    print("Episode status", result["episode"]["status"], flush=True)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("mode", choices=("run", "verify"))
    cli.add_argument("folder", type=Path)
    cli.add_argument("--variant", choices=tuple(CONTROLS))
    for key in ("runtime", "repo", "lab"):
        cli.add_argument("--" + key, type=Path)
    args = cli.parse_args()
    folder = args.folder.resolve()
    if args.mode == "run":
        roots = (args.runtime, args.repo, args.lab)
        if not all(roots) or folder.exists():
            cli.error("run needs --runtime --repo --lab and a new folder")
        run(*(p.resolve(strict=True) for p in roots), folder, args.variant or "static")
    elif args.variant:
        cli.error("verify infers the variant from the recorded host receipt")
    print(json.dumps(verify(folder)))


if __name__ == "__main__":
    main()
