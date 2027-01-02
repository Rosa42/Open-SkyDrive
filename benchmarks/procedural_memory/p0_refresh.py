"""Read-only display diagnostic. A timer repaints a private pad. No input or accepted action."""

from argparse import ArgumentParser
from hashlib import sha256
import json
from pathlib import Path
import time
from uuid import uuid4

from . import p0_pad as pad
from .osworld_trace_probe import ensure_idle
from .p0_guest import command, fresh_guest, runtime, wait_for_session
from .p0_ledger import append, fingerprint
from .p0_run import wait_before_boot
from .pilot.plan import require


_TIMER = """
    revision = 0
    def flip():
        nonlocal revision
        revision += 1
        paint(0x34CD62FF if revision % 2 else 0x5841CEFF)
        return True

    def sample():
        def color(window, x, y):
            try:
                buf = Gdk.pixbuf_get_from_window(window, x, y, 161, 121)
                stride = buf.get_rowstride()
                size = buf.get_n_channels()
                pixels = buf.get_pixels()
                points = {pixels[start:start+3] for start in (0, 160*size, 120*stride, 120*stride + 160*size)}
                if len(points) == 1:
                    return {bytes((88,65,206)): 'initial', bytes((52,205,98)): 'final'}.get(points.pop(), 'other')
                return 'other'
            except Exception:
                return 'missing'
        window = win.get_window()
        x, y = window.get_origin()[-2:]
        publish('watch.json', dict(revision=revision, composed=win.get_screen().is_composited(),
                window=color(window, 880-x, 480-y), root=color(Gdk.get_default_root_window(), 880, 480)))
        return True
    GLib.timeout_add(8000, flip)
    GLib.timeout_add(800, sample)
"""


def timer_window():
    target = "    button.connect('clicked', clicked)"
    require(pad._WINDOW.count(target) == 1, "fixture drift")
    return pad._WINDOW.replace(target, _TIMER)


def observe(guest, nonce):
    color = pad._pixels(guest, pad._FINAL, 5)
    screen = {None: "other", False: "initial", True: "final"}[color]
    data = json.loads(command(guest, ["cat", "/tmp/p0-pad-" + nonce + "/watch.json"], timeout=5))
    require(
        set(data) == {"composed", "revision", "window", "root"}
        and type(data["composed"]) is bool
        and type(data["revision"]) is int
        and data["revision"] >= 0
        and all(data[key] in ("initial", "final", "other", "missing") for key in ("window", "root")),
        "invalid display report",
    )
    return dict(screen=screen, **data)


def main():
    cli = ArgumentParser(description=__doc__)
    cli.add_argument("folder", type=Path)
    for key in ("runtime", "repo", "lab"):
        cli.add_argument("--" + key, required=True, type=Path)
    cli.add_argument("--wait-before-boot", type=int, default=0)
    args = cli.parse_args()
    if args.wait_before_boot < 0:
        cli.error("negative pre-boot wait")
    root, repo, lab = (p.resolve(strict=True) for p in (args.runtime, args.repo, args.lab))
    out = args.folder.resolve()
    ensure_idle()
    rt = runtime(root, repo, lab)
    wait_before_boot(args.wait_before_boot)
    out.mkdir(exist_ok=False)
    path = out / "refresh.jsonl"
    guest = rt.guest(rt.lab, timeout=300)
    nonce = uuid4().hex
    program = timer_window()
    start = time.monotonic()
    append(
        path,
        dict(
            stage="start",
            source=fingerprint(root),
            program=sha256(program.encode()).hexdigest(),
            observer=sha256(Path(__file__).read_bytes()).hexdigest(),
            mode="display_only",
            inputs=0,
        ),
    )
    try:
        with fresh_guest(rt, guest):
            ensure_idle(owned_guest=guest.proc)
            wait_for_session(guest)
            ensure_idle(owned_guest=guest.proc)
            command(guest, ["python3", "-c", pad._LAUNCH, nonce, "timer", program])
            origin = time.monotonic()
            for index in range(42):
                time.sleep(max(0, origin + index * 4 + 2 - time.monotonic()))
                if index % 5 == 0:
                    ensure_idle(owned_guest=guest.proc)
                begin = round((time.monotonic() - origin) * 1000)
                try:
                    data = observe(guest, nonce)
                except (OSError, ValueError):
                    data = dict(missing=True)
                append(path, dict(stage="sample", begin=begin, end=round((time.monotonic() - origin) * 1000), **data))
                print(begin, data, flush=True)
    except BaseException as exc:
        append(path, dict(stage="interrupted", conflict=isinstance(exc, SystemExit)))
        raise
    finally:
        append(
            path,
            dict(
                stage="closed",
                elapsed_ms=round((time.monotonic() - start) * 1000),
                cleaned=bool(guest.cleaned and guest.proc is None),
                boots=guest.boots,
            ),
        )


if __name__ == "__main__":
    main()
