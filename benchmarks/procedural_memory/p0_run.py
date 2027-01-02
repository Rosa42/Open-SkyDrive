"""Run P0 one fresh guest at a time. Never resume a claimed attempt or import expected verdicts."""

from argparse import ArgumentParser
from hashlib import sha256
from pathlib import Path
import subprocess
import sys
import time

from .osworld_trace_probe import HERE, checksum, ensure_idle
from .p0_guest import fresh_guest, runtime, wait_for_session
from .p0_ledger import (
    LIMIT_MS,
    PLAN,
    SAMPLE_MS,
    SLOTS,
    Ledger,
    append,
    checked,
    create,
    evaluate,
    fingerprint,
    flags,
    manifest,
    read_trial,
)
from .pilot.plan import opaque, require


def interruption(exc):
    """Only retain closed categories, never arbitrary messages from a guest."""
    if isinstance(exc, SystemExit) and str(exc).startswith("paused:"):
        return "resource_busy" if str(exc) != "paused: owned guest stopped" else "guest_stopped"
    if isinstance(exc, KeyboardInterrupt):
        return "cancelled"
    if isinstance(exc, TimeoutError):
        return "timeout"
    if isinstance(exc, OSError):
        return "io_error"
    return "unclassified"


def collect(adapter, env, fixture, ledger, pad):
    """Only this host may issue an input. Unknown effects keep their reservation."""
    png = adapter._png(env._get_obs())
    before = sha256(png).hexdigest()[:32]
    check = fixture.preflight()
    flags(check, ("bound", "ready", "clean"))
    ledger.effect("preflight", facts=check)
    require(check["ready"] and check["clean"], "unready control")
    if not check["bound"]:
        again = fixture.preflight()
        flags(again, check.keys())
        ledger.effect("recheck", facts=again)
        ledger.finish("not_sent")
        return before, sha256(adapter._png(env._get_obs())).hexdigest()[:32]

    action = {"action": "click", "x": 960, "y": 540} if pad else {"action": "key", "keys": ["ctrl", "s"]}
    acknowledged = None
    phases = []

    def record(event):
        nonlocal acknowledged
        require(
            set(event) == {"seq", "action", "frame", "stage"}
            and event["seq"] == 1
            and opaque(event["frame"])
            and event["action"] == action["action"],
            "unsafe record",
        )
        stage = event["stage"]
        if stage not in ("pending", "not_sent"):
            require(stage == ("prepared", "dispatching", "confirmed", "observed")[len(phases)], "invalid sequence")
        if stage == "dispatching":
            ledger.reserve()  # fsync before the transport is allowed to send
        if stage == "confirmed":
            acknowledged = ledger.ms()
        append(ledger.events, event)
        phases.append(stage)
        if stage == "dispatching":
            current = fixture.preflight()
            flags(current, ("bound", "ready", "clean"))
            ledger.effect("recheck", facts=current)
            require(current == check, "binding changed before transport")
        if stage == "confirmed":
            ledger.effect("confirmed", at=acknowledged)

    step = env.step
    observed = []

    def witness(*args, **kwargs):
        result = step(*args, **kwargs)
        observed.append(sha256(adapter._png(result[0])).hexdigest()[:32])
        return result

    env.step = witness
    try:
        image, done = adapter._recorded_step(env, adapter.action_for_guest(action), action["action"], 1, png, record)
    finally:
        env.step = step
    require(
        not done and acknowledged is not None and observed == [sha256(image).hexdigest()[:32]],
        "no matching command or observation",
    )

    verdict = "unknown"
    for offset in SAMPLE_MS:
        delay = acknowledged + offset - ledger.ms()
        if delay > 0:
            time.sleep(delay / 1000)
        begin = ledger.ms()
        # Leave 50 ms for the receipt write within the same hard deadline.
        remaining = (acknowledged + LIMIT_MS - begin - 50) / 1000
        if remaining <= 0:
            break
        sample = checked(fixture.observe(remaining), pad)
        ledger.effect("sample", begin=begin, values=sample)
        if ledger.ms() > acknowledged + LIMIT_MS:
            break
        result = evaluate(sample, pad)
        if result == "conflict":
            break
        if result == "ok":
            verdict = "ok"
            break
    ledger.finish(verdict)
    return before, observed[0]


def attempt(rt, folder, cohort, slot):
    from .p0_editor import Editor
    from .p0_pad import Pad

    ensure_idle()
    case = slot.split("-")[0]
    pad = case.startswith("G")
    log = Ledger(folder, cohort, slot)
    guest = None
    stage = "boot"
    print(slot, "claimed", flush=True)
    try:
        guest = rt.guest(rt.lab, timeout=300)
        with fresh_guest(rt, guest) as env:
            log.attempt("ready")
            stage = "setup"
            ensure_idle(owned_guest=guest.proc)
            wait_for_session(guest)
            ensure_idle(owned_guest=guest.proc)
            fixture = (Pad if pad else Editor)(guest, case, log.binding)
            fixture.prepare()
            log.attempt("prepared")
            stage = "measurement"
            ensure_idle(owned_guest=guest.proc)
            before, after = collect(rt.adapter, env, fixture, log, pad)
            stage = "cleanup"
        require(guest.cleaned and guest.proc is None and guest.boots == 1, "cleanup unconfirmed")
    except BaseException as exc:
        reason = interruption(exc)
        log.attempt(
            "interrupted",
            phase=stage,
            reason=reason,
            pending=log.pending,
            cleaned=bool(guest and guest.cleaned),
            events=len(log.events.read_bytes().splitlines()),
        )
        # Do not print arbitrary upstream diagnostic text or fixture contents.
        print(slot, stage, type(exc).__name__, flush=True)
        if reason == "resource_busy":
            print("Resource conflict, paused without starting the next slot", flush=True)
        if stage == "setup" and str(exc) in (
            "editor launch unavailable",
            "editor setup failed",
            "editor setup timeout: starting",
            "editor setup timeout: unready",
            "editor setup timeout: focus",
            "editor setup timeout: unavailable",
            "editor setup timeout: target",
            "GTK pad not ready, no input sent",
        ):
            print(str(exc), flush=True)
        raise SystemExit("interrupted; reconcile before another batch") from None
    log.attempt("closed", pending=log.pending, cleaned=True, events=len(log.events.read_bytes().splitlines()))
    log.seal(before, after, round(guest.boot_seconds[0] * 1000))
    row = read_trial(log.path, cohort)
    print(slot, row["verdict"], row["samples"], flush=True)
    return row


def gate(folder, count, *, diagnostic=False):
    """A separate reader knows the expected outcomes. Only its exit code controls continuation."""
    check = (
        "from benchmarks.procedural_memory.p0_audit import audit_prefix; "
        "from pathlib import Path; import sys; "
        "report = audit_prefix(Path(sys.argv[1]), diagnostic=sys.argv[3] == '1'); "
        "sys.exit(int(report['trials'] != int(sys.argv[2])))"
    )
    proc = subprocess.run(
        [sys.executable, "-B", "-c", check, str(folder), str(count), str(int(diagnostic))],
        cwd=HERE,
        timeout=30,
        creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
    )
    require(proc.returncode == 0, "prefix failed independent review; no further guests")


def wait_before_boot(seconds):
    """Wait only before claiming a slot. No running VM or pending action is held here."""
    require(type(seconds) is int and seconds >= 0, "invalid idle wait")
    deadline = time.monotonic() + seconds
    waiting = False
    while True:
        try:
            ensure_idle()
            return
        except SystemExit as exc:
            remaining = deadline - time.monotonic()
            if remaining <= 0 or str(exc) not in {
                "paused: guest or download active",
                "paused: another Python job",
                "paused: local model busy",
            }:
                raise
            if not waiting:
                print("Paused before claim, no guest running for this batch", flush=True)
                waiting = True
            time.sleep(min(remaining, 5))


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    for key in ("runtime", "repo", "lab"):
        cli.add_argument("--" + key, required=True, type=Path)
    modes = cli.add_mutually_exclusive_group()
    modes.add_argument("--through", choices=SLOTS, default=SLOTS[-1])
    modes.add_argument("--diagnostic", nargs="+", choices=SLOTS, help="Selected controls only, never an acceptance run")
    cli.add_argument(
        "--wait-before-boot",
        type=int,
        default=0,
        metavar="SECONDS",
        help="Wait for shared resources before each unclaimed slot after image verification",
    )
    args = cli.parse_args()
    if args.wait_before_boot < 0:
        cli.error("negative pre-boot wait")
    folder = args.folder.resolve()
    root, repo, lab = (p.resolve(strict=True) for p in (args.runtime, args.repo, args.lab))
    source = fingerprint(root)
    ensure_idle()
    diagnostic = args.diagnostic is not None
    if diagnostic:
        cohort = create(folder, source, diagnostic=args.diagnostic)
    else:
        cohort = manifest(folder) if folder.exists() else create(folder, source)
        require("mode" not in cohort, "cannot resume diagnostics")
    require(cohort["source"] == source and cohort["plan"] == checksum(PLAN), "frozen batch drift")
    slots = cohort["slots"]
    claimed = [slot for slot in slots if (folder / slot).exists()]
    require(claimed == slots[: len(claimed)], "noncontiguous attempts")
    gate(folder, len(claimed), diagnostic=diagnostic)
    remaining = slots[len(claimed) :] if diagnostic else slots[len(claimed) : slots.index(args.through) + 1]
    if not remaining:
        print("No unclaimed slots in this range")
        return
    rt = runtime(root, repo, lab)
    for slot in remaining:
        wait_before_boot(args.wait_before_boot)
        require(
            source == fingerprint(root) and manifest(folder) == cohort and checksum(PLAN) == cohort["plan"],
            "batch changed during execution",
        )
        attempt(rt, folder, cohort, slot)
        gate(folder, slots.index(slot) + 1, diagnostic=diagnostic)


if __name__ == "__main__":
    main()
