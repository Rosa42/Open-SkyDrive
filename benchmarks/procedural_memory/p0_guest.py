"""Isolated, fresh Ubuntu guests only. No live desktop, model or upstream task."""

from contextlib import contextmanager
from http.client import HTTPConnection
import json
import logging
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time
from types import SimpleNamespace

from .osworld_trace_probe import HERE, IMAGE, SCHEDULE, STUDY, UPSTREAM, checksum, ensure_idle
from .pilot.plan import require


def command(guest, args, timeout=20):
    """Trusted fixture code supplies argv. Do not log guest data or retry failed requests."""
    require(guest.proc.poll() is None and timeout > 0, "guest unavailable")
    conn = HTTPConnection("127.0.0.1", guest.forwards[0], timeout=timeout)
    try:
        payload = json.dumps(dict(command=args, shell=False)).encode()
        conn.request("POST", "/execute", payload, {"Content-Type": "application/json"})
        with conn.getresponse() as reply:
            require(reply.status == 200, "fixture transport error")
            result = json.loads(reply.read(65537))
        require(result.get("returncode") == 0 and type(result.get("output")) is str, "fixture error")
        return result["output"].strip()
    finally:
        conn.close()


def wait_for_session(guest):
    """A correctly sized boot frame can still be a black pre-login desktop."""
    args = [
        "gdbus",
        "call",
        "--session",
        "--dest",
        "org.gnome.SessionManager",
        "--object-path",
        "/org/gnome/SessionManager",
        "--method",
        "org.gnome.SessionManager.IsSessionRunning",
    ]
    deadline = time.monotonic() + 140
    while (remaining := deadline - time.monotonic()) > 0:
        require(guest.proc.poll() is None, "guest stopped")
        try:
            if command(guest, args, timeout=min(8, remaining)) == "(true,)" and time.monotonic() <= deadline:
                return
        except (OSError, ValueError):
            pass
        time.sleep(min(3, max(0, deadline - time.monotonic())))
    raise TimeoutError("desktop session unavailable")


def runtime(root, repo, lab):
    ensure_idle()
    require(not os.getenv("OSWORLD_VM_SECRET_MOUNTS"), "mounts forbidden")
    for key in ("HTTP_PROXY", "HTTPS_PROXY", "ALL_PROXY", "OPENCODE_API_KEY", "OPENCODE_GO_API_KEY"):
        os.environ.pop(key, None)
    os.environ.update(NO_PROXY="127.0.0.1,localhost", PYGAME_HIDE_SUPPORT_PROMPT="1")
    logging.disable(logging.CRITICAL)
    sys.path.insert(0, str(HERE / STUDY))
    import verified_adapter as adapter

    sys.path.insert(0, str(root / STUDY))
    import qemu_guest as qemu
    import verified_schedule as schedule

    for module, origin in [(adapter, HERE), (schedule, root), (qemu, root)]:
        require(Path(module.__file__).resolve() == origin / STUDY / (module.__name__ + ".py"), "wrong module")
    plan, _ = schedule.frozen(repo)
    require(schedule.REV == UPSTREAM and plan["pilot_sha256"] == SCHEDULE, "schedule drift")
    sys.path.insert(0, str(repo))
    os.chdir(repo)
    from desktop_env.desktop_env import DesktopEnv

    require(
        Path(sys.modules[DesktopEnv.__module__].__file__).resolve() == repo / "desktop_env/desktop_env.py",
        "unexpected DesktopEnv",
    )
    base = qemu.Guest(lab)
    print("Checking pinned base image", flush=True)
    require(base.identity["image"] == IMAGE == checksum(base.base), "base image drift")

    # The runner rechecks availability after hashing, before claiming each slot.
    class SingleBoot(qemu.Guest):
        """Use the existing restricted command and health check; scope disposable files to this attempt."""

        def start_emulator(self, vm, headless, os_type):
            self._path(vm)
            self._check_base()
            require(headless is True and os_type == "Ubuntu" and self.boots == 0, "unexpected start")
            require(self.identity == base.identity, "image changed")
            self.forwards = qemu.ports()
            env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "PATH"}}
            env.update(TMP=self.scratch, TEMP=self.scratch, TMPDIR=self.scratch)
            ensure_idle()
            self.proc = subprocess.Popen(
                qemu.command(self.folder, self.forwards),
                cwd=self.folder,
                env=env,
                stdin=subprocess.DEVNULL,
                stdout=subprocess.DEVNULL,
                stderr=subprocess.DEVNULL,
                creationflags=qemu.NO_WINDOW,
            )
            self.boots += 1
            self._ready()

    return SimpleNamespace(adapter=adapter, guest=SingleBoot, qemu=qemu, desktop=DesktopEnv, lab=lab)


@contextmanager
def fresh_guest(rt, guest):
    # No shared lab files are removed. TemporaryDirectory only owns its newly created child.
    with TemporaryDirectory(prefix="pm-boot-", dir=rt.lab) as tmp:
        guest.scratch = tmp
        env = None
        try:
            env = rt.qemu.make_env(rt.desktop, guest, Path(tmp) / "cache")
            rt.adapter._check_env(env)
            yield env
        finally:
            try:
                if env is not None:
                    env.close()
            finally:
                guest.stop_emulator(guest.base)
