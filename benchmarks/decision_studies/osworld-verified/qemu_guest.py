"""Dedicated disposable OSWorld guest for local software emulation. No host desktop input."""

from hashlib import sha256
import json
import os
from pathlib import Path
import socket
import subprocess
import time
from types import FunctionType
from urllib.request import build_opener, ProxyHandler
import zipfile


ARCHIVE_SIZE = 12273896463
ARCHIVE_SHA256 = "b795b6cd4c69b252c1b4f10150a347795555032501b60fd031751ed09b896712"
ARCHIVE_URL = "https://huggingface.co/datasets/xlangai/ubuntu_osworld/resolve/main/Ubuntu.qcow2.zip"
VM_NAME = "Ubuntu.qcow2"
NO_WINDOW = getattr(subprocess, "CREATE_NO_WINDOW", 0)


def prepare(folder):
    """Accept exactly the release archive. Never overwrite a base image or reuse a partial write."""
    archive = folder / (VM_NAME + ".zip")
    if archive.stat().st_size != ARCHIVE_SIZE:
        raise ValueError("unexpected release size")
    with archive.open("rb") as source:
        from hashlib import file_digest

        if file_digest(source, "sha256").hexdigest() != ARCHIVE_SHA256:
            raise ValueError("unexpected release hash")
    partial = folder / (VM_NAME + ".partial")
    target = folder / VM_NAME
    stamp = folder / "image-id.json"
    if target.exists() or stamp.exists():
        raise FileExistsError("base image already present")
    digest = sha256()
    with zipfile.ZipFile(archive) as z:
        if z.namelist() != [VM_NAME] or not 0 < z.getinfo(VM_NAME).file_size < 60 * 1024**3:
            raise ValueError("unexpected archive layout")
        with z.open(VM_NAME) as source, partial.open("xb") as out:
            while chunk := source.read(4 * 1024**2):
                digest.update(chunk)
                out.write(chunk)
    info = json.loads(
        subprocess.check_output(
            [str(folder / "qemu/qemu-img.exe"), "info", "-f", "qcow2", "--output=json", str(partial)],
            timeout=60,
            creationflags=NO_WINDOW,
        )
    )
    if "backing-filename" in info or info["virtual-size"] != 50 * 1024**3:
        raise ValueError("unexpected backing or geometry")
    partial.rename(target)
    identity = dict(
        archive=ARCHIVE_SHA256, image=digest.hexdigest(), size=target.stat().st_size, modified=target.stat().st_mtime_ns
    )
    with stamp.open("x", encoding="ascii") as out:
        json.dump(identity, out)
    return identity


def ports():
    from contextlib import ExitStack

    with ExitStack() as stack:
        handles = [stack.enter_context(socket.socket()) for _ in range(3)]
        for sock in handles:
            sock.bind(("127.0.0.1", 0))
        return tuple(sock.getsockname()[1] for sock in handles)


def command(folder, forwards):
    if len(forwards) != 3 or len(set(forwards)) != 3 or not all(type(p) is int and 1024 <= p < 65536 for p in forwards):
        raise ValueError("invalid forwarded ports")
    # Only the three APIs used by the pinned harness. No bridge, default
    # outbound route, shared directory, USB passthrough, VNC or clipboard.
    net = "user,model=virtio-net-pci,restrict=on"
    for local, guest in zip(forwards, (5000, 9222, 8080), strict=True):
        net += f",hostfwd=tcp:127.0.0.1:{local}-:{guest}"
    return [
        str(folder / "qemu/qemu-system-x86_64.exe"),
        "-L",
        str(folder / "qemu/share"),
        "-machine",
        "pc",
        "-accel",
        "tcg,thread=multi",
        "-cpu",
        "max",
        "-smp",
        "4",
        "-m",
        "4096",
        "-drive",
        f"file={VM_NAME},format=qcow2,if=virtio,snapshot=on",
        "-boot",
        "c",
        "-nic",
        net,
        "-usb",
        "-device",
        "usb-tablet",
        "-vga",
        "std",
        "-global",
        "VGA.xres=1920",
        "-global",
        "VGA.yres=1080",
        "-display",
        "none",
        "-serial",
        "none",
        "-monitor",
        "none",
        "-no-reboot",
    ]


class Guest:
    """One process owned by this runner. Never enumerate, reset or stop unrelated VMs."""

    def __init__(self, folder, *, timeout=900):
        self.folder = folder.resolve(strict=True)
        self.base = self.folder / VM_NAME
        self.identity = json.loads((self.folder / "image-id.json").read_bytes())
        self._check_base()
        self.timeout = timeout
        self.proc = None
        self.boot_seconds = []
        self.cleaned = False
        self.boots = 0

    def _check_base(self):
        stat = self.base.stat()
        if (
            self.base.is_symlink()
            or self.identity["archive"] != ARCHIVE_SHA256
            or (stat.st_size, stat.st_mtime_ns) != (self.identity["size"], self.identity["modified"])
        ):
            raise ValueError("unexpected base disk")

    def _path(self, vm):
        if Path(vm).resolve() != self.base:
            raise ValueError("foreign VM")

    def _ready(self):
        from io import BytesIO
        from PIL import Image

        opener = build_opener(ProxyHandler({}))
        url = f"http://127.0.0.1:{self.forwards[0]}/screenshot"
        start = time.monotonic()
        last = 0
        configured = False
        while time.monotonic() - start < self.timeout:
            if self.proc.poll() is not None:
                raise RuntimeError("guest exited during boot")
            elapsed = time.monotonic() - start
            if elapsed - last >= 30:
                print(f"Guest boot in progress, {int(elapsed)} s", flush=True)
                last = elapsed
            try:
                with opener.open(url, timeout=10) as response:
                    data = response.read(16 * 1024**2 + 1)
                    if response.status != 200 or len(data) > 16 * 1024**2:
                        raise OSError("bad boot frame")
                    with Image.open(BytesIO(data), formats=["PNG", "JPEG"]) as img:
                        size = img.size
                        img.verify()
                    if size == (1920, 1080):
                        self.boot_seconds.append(round(time.monotonic() - start, 2))
                        print("Guest ready at 1920x1080", self.boot_seconds[-1], flush=True)
                        return
                if not configured:
                    # Fixed display setup only, before any task, inside this new guest.
                    from urllib.request import Request

                    configured = True
                    print("Initial guest geometry", size, flush=True)
                    payload = json.dumps(dict(command=["xrandr", "-s", "1920x1080"], shell=False)).encode()
                    req = Request(
                        url.removesuffix("screenshot") + "execute",
                        data=payload,
                        headers={"Content-Type": "application/json"},
                    )
                    with opener.open(req, timeout=30) as response:
                        if json.load(response).get("returncode") != 0:
                            raise RuntimeError("guest could not set required display mode")
                elif elapsed > 60:
                    raise RuntimeError("unexpected guest resolution")
            except (OSError, ConnectionError):
                pass
            time.sleep(2)
        raise TimeoutError("no verified guest screenshot")

    def start_emulator(self, vm, headless, os_type):
        self._path(vm)
        self._check_base()
        if self.proc is not None or headless is not True or os_type != "Ubuntu":
            raise ValueError("exclusive headless Ubuntu only")
        self.cleaned = False
        self.forwards = ports()
        env = {k: v for k, v in os.environ.items() if k.upper() in {"SYSTEMROOT", "WINDIR", "PATH"}}
        env.update(TMP=str(self.folder), TEMP=str(self.folder), TMPDIR=str(self.folder))
        self.proc = subprocess.Popen(
            command(self.folder, self.forwards),
            cwd=self.folder,
            env=env,
            stdin=subprocess.DEVNULL,
            stdout=subprocess.DEVNULL,
            creationflags=NO_WINDOW,
        )
        self.boots += 1
        try:
            self._ready()
        except BaseException:
            self.stop_emulator(vm)
            raise

    def get_ip_address(self, vm):
        self._path(vm)
        if self.proc is None or self.proc.poll() is not None:
            raise RuntimeError("guest not running")
        server, chrome, vlc = self.forwards
        return f"127.0.0.1:{server}:{chrome}:0:{vlc}"

    def stop_emulator(self, vm):
        self._path(vm)
        if self.proc is not None:
            if self.proc.poll() is None:
                self.proc.terminate()
            self.proc.wait(timeout=20)
            self.proc = None
            self._check_base()
            self.cleaned = True

    def revert_to_snapshot(self, vm, snapshot_name):
        if snapshot_name != "init_state":
            raise ValueError("unexpected reset")
        self.stop_emulator(vm)
        return vm


def make_env(desktop_env, guest, cache):
    """Substitute only the VM provider in a private copy of the pinned constructor.

    Use upstream Docker's fresh-boot semantics. The task, step, setup, screen,
    controller, evaluator and scoring paths remain those of DesktopEnv.
    """
    if os.environ.get("OSWORLD_VM_SECRET_MOUNTS"):
        raise ValueError("no host secret mounts")

    def factory(name, region, use_proxy):
        if name != "docker" or region is not None or use_proxy is not False:
            raise ValueError("unexpected provider settings")
        return None, guest

    init = desktop_env.__init__
    key = "create_vm_manager_and_provider"
    if key not in init.__code__.co_names:
        raise ValueError("incompatible upstream provider factory")
    local = FunctionType(
        init.__code__, {**init.__globals__, key: factory}, init.__name__, init.__defaults__, init.__closure__
    )
    local.__kwdefaults__ = init.__kwdefaults__

    class Bound(desktop_env):
        __init__ = local

    env = Bound(
        provider_name="docker",
        path_to_vm=str(guest.base),
        cache_dir=str(cache),
        action_space="computer_13",
        screen_size=(1920, 1080),
        headless=True,
        os_type="Ubuntu",
        require_a11y_tree=False,
        require_terminal=False,
        enable_proxy=False,
        vm_secret_mounts=[],
        recording_update="off",
    )
    if env.provider is not guest or not guest.boot_seconds:
        raise RuntimeError("wrong guest")
    return env
