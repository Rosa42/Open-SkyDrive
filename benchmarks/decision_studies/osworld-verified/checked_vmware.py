"""Exclusive Workstation guest lifecycle. No default runner, VMware import or CLI."""

from contextlib import contextmanager
from ipaddress import IPv4Address, IPv4Network
from math import isfinite
import os
from pathlib import Path
import re
from threading import Lock
from time import monotonic, sleep as wait
from types import FunctionType


class LifecycleError(RuntimeError):
    """Discard this session. Caller verifies residual state separately."""


def require(valid):
    if not valid:
        raise LifecycleError("unconfirmed guest lifecycle")


class CheckedVMware:
    def __init__(self, vmx, snapshot, runner, *, timeout, clock=monotonic):
        path = Path(vmx)
        if (
            not path.is_absolute()
            or path.suffix.lower() != ".vmx"
            or ".." in path.parts
            or not str(path).isprintable()
            or os.path.expandvars(str(path)) != str(path)
            or not isinstance(snapshot, str)
            or not re.fullmatch(r"[A-Za-z0-9_][A-Za-z0-9_. -]{0,127}", snapshot)
            or snapshot.endswith(" ")
            or not callable(runner)
            or not callable(clock)
            or type(timeout) not in (int, float)
            or not isfinite(timeout)
            or timeout <= 0
        ):
            raise ValueError("explicit guest, snapshot, runner and timeout required")
        self.vmx, self.snapshot = str(path), snapshot
        self._run, self._timeout, self._clock = runner, timeout, clock
        self._phase = "new"
        self._lock = Lock()

    @contextmanager
    def _transition(self, path, phases, target):
        require(self._lock.acquire(blocking=False))
        try:
            require(path == self.vmx and self._phase in phases)
            yield
            self._phase = target
        except BaseException:
            self._phase = "unknown"
            raise
        finally:
            self._lock.release()

    def _command(self, *args):
        argv = ("vmrun", "-T", "ws", *args)
        try:
            start = self._clock()
            receipt = self._run(argv, timeout=self._timeout)
            require(0 <= self._clock() - start <= self._timeout)
            require(receipt.args == argv and type(receipt.returncode) is int and receipt.returncode == 0)
            require(type(receipt.stdout) is str)
            return receipt.stdout.strip()
        except Exception:
            raise LifecycleError("missing or invalid vmrun receipt") from None

    def _inventory(self, title, *args):
        lines = self._command(*args).splitlines()
        require(lines and lines[0] == f"Total {title}: {len(lines) - 1}" and all(lines))
        return lines[1:]

    def _verify(self, running):
        paths = self._inventory("running VMs", "list")
        require(paths == ([self.vmx] if running else []))

    def _restore(self):
        self._verify(False)
        snapshots = self._inventory("snapshots", "listSnapshots", self.vmx)
        require(snapshots.count(self.snapshot) == 1)
        self._command("revertToSnapshot", self.vmx, self.snapshot)
        self._verify(False)

    def _stop(self):
        self._verify(True)
        self._command("stop", self.vmx)
        self._verify(False)

    def start_emulator(self, path_to_vm, headless, os_type):
        with self._transition(path_to_vm, ("new", "restored"), "started"):
            require(headless is True and os_type == "Ubuntu")
            if self._phase == "new":
                self._restore()
            else:
                self._verify(False)
            self._command("start", self.vmx, "nogui")
            self._verify(True)

    def get_ip_address(self, path_to_vm):
        with self._transition(path_to_vm, ("started",), "ready"):
            self._verify(True)
            try:
                addr = IPv4Address(self._command("getGuestIPAddress", self.vmx, "-wait"))
            except ValueError:
                raise LifecycleError("invalid guest address") from None
            require(any(addr in IPv4Network(block) for block in ("10.0.0.0/8", "172.16.0.0/12", "192.168.0.0/16")))
            return str(addr)

    def revert_to_snapshot(self, path_to_vm, snapshot_name):
        with self._transition(path_to_vm, ("ready",), "restored"):
            require(snapshot_name == self.snapshot)
            self._stop()
            self._restore()
            return self.vmx

    def stop_emulator(self, path_to_vm, region=None, *args, **kwargs):
        with self._transition(path_to_vm, ("ready",), "closed"):
            self._stop()

    def save_state(self, path_to_vm, snapshot_name):
        raise LifecycleError("immutable guest snapshot")


def make_environment(env_type, provider, *, cache_dir):
    """Bind only the pinned DesktopEnv constructor. Caller supplies both dependencies."""
    require(isinstance(provider, CheckedVMware) and provider._phase == "new")
    require(not os.environ.get("OSWORLD_VM_SECRET_MOUNTS"))

    def factory(name, region, use_proxy):
        require(name == "vmware" and region is None and use_proxy is False)
        return None, provider  # No allocation or migration with an explicit, invariant path.

    init = env_type.__init__
    name = "create_vm_manager_and_provider"
    require(name in init.__code__.co_names and name in init.__globals__)
    isolated = FunctionType(
        init.__code__, {**init.__globals__, name: factory}, init.__name__, init.__defaults__, init.__closure__
    )
    isolated.__kwdefaults__ = init.__kwdefaults__

    class BoundEnvironment(env_type):
        __init__ = isolated

    env = BoundEnvironment(
        provider_name="vmware",
        path_to_vm=provider.vmx,
        snapshot_name=provider.snapshot,
        cache_dir=cache_dir,
        headless=True,
        os_type="Ubuntu",
        action_space="computer_13",
        screen_size=(1920, 1080),
        require_a11y_tree=False,
        require_terminal=False,
        vm_secret_mounts=[],
        enable_proxy=False,
    )
    require(env.provider is provider and provider._phase == "ready")
    return env


def checked_episode(env_type, provider, config, decide, *, cache_dir, sleep=wait, record_step=None):
    """One exclusive guest per episode. Unconfirmed cleanup invalidates any reward."""
    from verified_adapter import episode

    row = dict(id=config["id"], status="environment_error", reward=None, steps=0, truncated=False)
    try:
        env = make_environment(env_type, provider, cache_dir=cache_dir)
    except Exception:
        return row
    try:
        row = episode(env, config, decide, sleep=sleep, record_step=record_step)
    finally:
        try:
            require(env.provider is provider)
            env.close()
            require(provider._phase == "closed")
            provider._verify(False)
        except Exception:
            row.update(prior_status=row["status"], status="cleanup_unknown", reward=None)
    return row
