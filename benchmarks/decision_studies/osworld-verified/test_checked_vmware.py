"""No upstream imports, virtual machines, subprocesses, or real clocks."""

from pathlib import Path
from types import SimpleNamespace

import pytest

from checked_vmware import CheckedVMware, LifecycleError, make_environment

VMX = str(Path.cwd() / "test guest.vmx")
FOREIGN = str(Path.cwd() / "unrelated.vmx")
SNAP = "init_state"


class Fake:
    def __init__(self):
        self.running = []
        self.calls = []
        self.now = 0
        self.after = lambda op, receipt: None

    def __call__(self, argv, *, timeout):
        assert argv[:3] == ("vmrun", "-T", "ws")
        assert timeout == 12
        op, *args = argv[3:]
        self.calls.append(op)
        text = ""
        if op == "list":
            assert args == []
            text = f"Total running VMs: {len(self.running)}\r\n" + "\n".join(self.running)
        elif op == "listSnapshots":
            assert args == [VMX]
            text = "Total snapshots: 1\n" + SNAP
        elif op == "start":
            assert args == [VMX, "nogui"] and not self.running
            self.running = [VMX]
        elif op == "revertToSnapshot":
            assert args == [VMX, SNAP] and not self.running
            self.now += 7
        elif op == "getGuestIPAddress":
            assert args == [VMX, "-wait"] and self.running == [VMX]
            text = "192.168.8.23\r\n"
        elif op == "stop":
            assert args == [VMX] and self.running == [VMX]
            self.running.clear()
        else:
            pytest.fail(op)
        result = SimpleNamespace(args=argv, returncode=0, stdout=text)
        self.after(op, result)
        return result

    def bind(self):
        return CheckedVMware(VMX, SNAP, self, timeout=12, clock=lambda: self.now)


def create_vm_manager_and_provider(*args, **kwargs):
    pytest.fail("uncontrolled global factory")


class FakeEnv:
    def __init__(self, *, provider_name, path_to_vm, snapshot_name, cache_dir, **options):
        self.manager, self.provider = create_vm_manager_and_provider(provider_name, None, use_proxy=False)
        self.path, self.snapshot, self.options = path_to_vm, snapshot_name, options
        self.start()

    def start(self):
        self.provider.start_emulator(self.path, self.options["headless"], self.options["os_type"])
        assert self.provider.get_ip_address(self.path) == "192.168.8.23"

    def reset(self, setup):
        assert self.provider.revert_to_snapshot(self.path, self.snapshot) == self.path
        self.start()
        setup()

    def close(self):
        self.provider.stop_emulator(self.path)


def test_local_binding_enforces_order_and_preserves_global(monkeypatch):
    monkeypatch.delenv("OSWORLD_VM_SECRET_MOUNTS", raising=False)
    fake = Fake()
    provider = fake.bind()
    original = create_vm_manager_and_provider
    env = make_environment(FakeEnv, provider, cache_dir="private")
    assert env.provider is provider and env.options["action_space"] == "computer_13"
    assert env.options["vm_secret_mounts"] == [] and env.options["require_a11y_tree"] is False
    assert FakeEnv.__init__.__globals__["create_vm_manager_and_provider"] is original
    env.reset(lambda: fake.calls.append(("setup", fake.now)))
    env.close()
    assert fake.calls.count("revertToSnapshot") == 2
    assert fake.calls.count("start") == 2
    assert fake.calls[-4:] == [("setup", 14), "list", "stop", "list"]
    assert not fake.running


@pytest.mark.parametrize("op", ["list", "listSnapshots", "revertToSnapshot", "start", "getGuestIPAddress", "stop"])
@pytest.mark.parametrize("failure", ["timeout", "late", "nonzero", "fake_receipt", "bool"])
def test_failures_before_task_are_terminal(op, failure, monkeypatch):
    monkeypatch.delenv("OSWORLD_VM_SECRET_MOUNTS", raising=False)
    fake = Fake()
    provider = fake.bind()
    env = make_environment(FakeEnv, provider, cache_dir="private")

    def fault(command, receipt):
        if command == op:
            if failure == "timeout":
                raise TimeoutError("private diagnostic")
            if failure == "late":
                fake.now += 13
            if failure == "nonzero":
                receipt.returncode = 1
            if failure == "fake_receipt":
                receipt.args = ("some other VM",)
            if failure == "bool":
                receipt.returncode = False

    fake.after = fault
    with pytest.raises(LifecycleError) as exc:
        env.reset(lambda: pytest.fail("setup after failed command"))
    assert "private diagnostic" not in str(exc.value)
    count = len(fake.calls)
    assert fake.calls[-1] == op
    with pytest.raises(LifecycleError):
        env.close()
    assert len(fake.calls) == count


@pytest.mark.parametrize("running", [[VMX], [FOREIGN], [VMX, FOREIGN]])
def test_no_adoption_or_uncontrolled_cleanup(running):
    fake = Fake()
    fake.running = running
    provider = fake.bind()
    with pytest.raises(LifecycleError):
        provider.start_emulator(VMX, True, "Ubuntu")
    with pytest.raises(LifecycleError):
        provider.stop_emulator(VMX)
    assert fake.calls == ["list"]


@pytest.mark.parametrize("command, bad", [
    ("list", "Total running VMs: 1"),
    ("list", "Total running VMs: 0\n" + FOREIGN),
    ("list", ""),
    ("listSnapshots", "Total snapshots: 1\nwrong"),
    ("listSnapshots", "Total snapshots: 2\ninit_state\ninit_state"),
    ("listSnapshots", "unknown"),
    ("getGuestIPAddress", "unavailable"),
    ("getGuestIPAddress", "127.0.0.1"),
])
def test_reject_unexpected_inventory_or_ip(command, bad):
    fake = Fake()
    fake.after = lambda op, receipt: setattr(receipt, "stdout", bad) if op == command else None
    provider = fake.bind()
    with pytest.raises(LifecycleError):
        provider.start_emulator(VMX, True, "Ubuntu")
        provider.get_ip_address(VMX)
    assert fake.calls[-1] == command


@pytest.mark.parametrize("op", ["start", "stop", "revertToSnapshot"])
def test_postcondition_is_checked_even_after_zero_exit(op):
    fake = Fake()
    provider = fake.bind()

    def stale(command, _):
        if command == op:
            fake.running = [FOREIGN] if op == "start" else [VMX]

    fake.after = stale
    with pytest.raises(LifecycleError):
        provider.start_emulator(VMX, True, "Ubuntu")
        provider.get_ip_address(VMX)
        provider.stop_emulator(VMX)
    assert fake.calls[-2:] == [op, "list"]


@pytest.mark.parametrize("fn, args", [
    ("start_emulator", (FOREIGN, True, "Ubuntu")),
    ("start_emulator", (VMX, False, "Ubuntu")),
    ("start_emulator", (VMX, True, "Windows")),
    ("get_ip_address", (VMX,)), ("stop_emulator", (VMX,)),
    ("revert_to_snapshot", (VMX, SNAP)), ("save_state", (VMX, SNAP)),
])
def test_wrong_target_or_order(fn, args):
    fake = Fake()
    with pytest.raises(LifecycleError):
        getattr(fake.bind(), fn)(*args)
    assert not fake.calls


def test_wrong_snapshot_does_not_trigger_stop():
    fake = Fake()
    provider = fake.bind()
    provider.start_emulator(VMX, True, "Ubuntu")
    provider.get_ip_address(VMX)
    count = len(fake.calls)
    with pytest.raises(LifecycleError):
        provider.revert_to_snapshot(VMX, "different")
    assert len(fake.calls) == count


@pytest.mark.parametrize("path, name", [
    ("relative.vmx", SNAP), ("", SNAP), (VMX + ".old", SNAP), (VMX, ""),
    (VMX, "../outside"), (VMX, "bad\nname"),
])
def test_reject_invalid_configuration(path, name):
    with pytest.raises(ValueError):
        CheckedVMware(path, name, Fake(), timeout=12)


def test_environment_must_be_clean_before_construction(monkeypatch):
    monkeypatch.setenv("OSWORLD_VM_SECRET_MOUNTS", "dummy")
    fake = Fake()
    with pytest.raises(LifecycleError):
        make_environment(FakeEnv, fake.bind(), cache_dir="private")
    assert not fake.calls


@pytest.mark.parametrize("mode", ["ok", "nonzero", "ignored", "residual", "boot_failed"])
def test_only_count_scores_after_confirmed_close(mode, monkeypatch):
    from io import BytesIO
    from PIL import Image
    from checked_vmware import checked_episode
    from verified_adapter import aggregate

    monkeypatch.delenv("OSWORLD_VM_SECRET_MOUNTS", raising=False)
    fake = Fake()
    buf = BytesIO()
    Image.new("RGB", (1920, 1080)).save(buf, "PNG")
    calls = []

    class Guest(FakeEnv):
        def start(self):
            super().start()
            self.__dict__.update(self.options)
            self.screen_width, self.screen_height = self.screen_size
            self.controller = SimpleNamespace(execute_python_command=lambda _: pytest.fail())

        def reset(self, task_config):
            super().reset(lambda: calls.append("setup"))

        def _get_obs(self):
            return {"screenshot": buf.getvalue()}

        def step(self, command, pause):
            assert command == "DONE"
            calls.append("step")
            return self._get_obs(), 0, True, {}

        def evaluate(self):
            calls.append("evaluate")
            return 1

        def close(self):
            if mode == "ignored":
                return
            if mode == "nonzero":
                fake.after = lambda op, r: setattr(r, "returncode", 1) if op == "stop" else None
            super().close()
            if mode == "residual":
                fake.running = [VMX]

    if mode == "boot_failed":
        fake.running = [FOREIGN]
    row = checked_episode(Guest, fake.bind(), dict(id="x", instruction="stop"), lambda *_: dict(action="done"),
                          cache_dir="private", sleep=lambda _: None)
    assert calls == ([] if mode == "boot_failed" else ["setup", "step", "evaluate"])
    assert row["reward"] == (1 if mode == "ok" else None)
    assert row["steps"] == (0 if mode == "boot_failed" else 1)
    assert aggregate(["x"], [row])["complete_mean"] == (1 if mode == "ok" else None)
