"""Windows process-boundary check for an isolated, explicitly announced form.

Only the spawned host sends messages to its own non-displayable controls.
Test the real PID/TID binding and event hooks below the foreground gate.
The product foreground check must independently refuse this hidden host.
"""

import argparse
from dataclasses import replace
import json
import multiprocessing
import os
from pathlib import Path
import subprocess
import sys
from tempfile import TemporaryDirectory
import time

from procedural_memory import windows_source as src
from procedural_memory.contract import Profile
from procedural_memory.private import protect
from procedural_memory.trace import TraceStore
from .native_observation import message_form, _CANARY


def _host(pipe):
    import win32gui as gui
    import win32con as c

    with pipe, message_form() as ((hwnd, edit, button, status), calls, profile):
        pipe.send((hwnd, profile.as_dict()))
        while not gui.PumpWaitingMessages():
            if not pipe.poll(0.002):
                continue
            command = pipe.recv()
            if command == "stop":
                return
            if command == "edit":
                gui.SetWindowText(edit, _CANARY)
            elif command == "invoke":
                gui.SendMessage(hwnd, c.WM_COMMAND, 20, button)
            elif command == "password":
                gui.SendMessage(edit, c.EM_SETPASSWORDCHAR, ord("*"), 0)
            elif command in ("valid", "invalid", "checking", "ready"):
                gui.SetWindowText(status, command.title())
            else:
                raise AssertionError("unexpected synthetic input")
            pipe.send(len(calls))


def _recv(pipe):
    if not pipe.poll(5):
        raise AssertionError("host timeout")
    return pipe.recv()


def _must_refuse(fn, *args):
    try:
        fn(*args)
    except src._Boundary:
        return
    raise AssertionError("expected refusal")


def _observe(store, pipe, pid, parent):
    hwnd, spec = _recv(pipe)
    profile = Profile(**spec)
    owner = src._Owner.bind(hwnd, profile)
    assert owner.pid == pid != os.getpid() and owner.birth > 0 and owner.tid > 0
    other = "0" if profile.version[0] != "0" else "1"
    _must_refuse(src._Owner.bind, hwnd, replace(profile, version=other + profile.version[1:]))
    controls, state = src._layout(hwnd, profile)
    _must_refuse(src._snapshot, owner, profile, controls)
    mode = "correction" if parent else "routine"
    session = src._Stream(store, profile, mode, parent=parent, start=src._now(), state=state, seconds=20)
    actions = [("edit", "idle"), ("state", "checking")]
    if parent:
        actions += [("invoke", "checking"), ("state", "invalid")]
    actions += [("state", "valid"), ("invoke", "valid"), ("state", "ready")]
    calls = 0
    with src._Events(owner, controls) as events:
        for kind, state in actions:
            pipe.send(state if kind == "state" else kind)
            calls += int(kind == "invoke")
            assert _recv(pipe) == calls
            deadline = time.monotonic() + 0.45
            while time.monotonic() < deadline:
                time.sleep(0.025)
                batch = events.drain()
                if batch:
                    break
            else:
                raise AssertionError("missing cross-process event")
            assert src._Owner.bind(hwnd, profile) == owner
            fresh, visible = src._layout(hwnd, profile)
            assert fresh == controls
            src._apply(session, batch, visible, now=src._now())
    session.finish(now=src._now())
    observed = store.events(session.session)
    assert [(e.kind, e.state) for e in observed] == actions
    assert all(e.actor == ("app" if e.kind == "state" else "unknown") for e in observed)
    pipe.send("password")
    assert _recv(pipe) == calls
    _must_refuse(src._layout, hwnd, profile)
    return session.session, dict(mode=mode, invocations=calls, observations=len(observed))


def _episode(store, parent=None):
    ctx = multiprocessing.get_context("spawn")
    client, server = ctx.Pipe()
    process = ctx.Process(target=_host, args=(server,))
    process.start()
    server.close()
    with client:
        try:
            result = _observe(store, client, process.pid, parent)
        finally:
            try:
                client.send("stop")
            except OSError:
                pass
            process.join(3)
            if process.is_alive():
                process.terminate()
                process.join(3)
    assert process.exitcode == 0
    return result


def _cli(root, *args):
    cmd = [sys.executable, "-B", "-m", "procedural_memory", "--directory", str(root), *args]
    output = subprocess.run(cmd, capture_output=True, timeout=10, creationflags=subprocess.CREATE_NO_WINDOW)
    if output.returncode or output.stderr:
        raise AssertionError("management command failed")
    assert _CANARY.encode() not in output.stdout
    return json.loads(output.stdout)


def run(root):
    protect(root)
    store = TraceStore(root / "traces.sqlite")
    first, a = _episode(store)
    assert _cli(root, "learn")["candidates"] == 0
    _, b = _episode(store)
    assert _cli(root, "learn")["candidates"] == 2
    _, c = _episode(store, parent=first)
    assert _cli(root, "learn")["candidates"] == 4
    drafts = _cli(root, "drafts")
    support = {d["pattern"]["kind"]: len(d["sources"]) for d in drafts}
    assert support == {"program": 2, "semantic": 2, "guard": 1, "recovery": 1}
    assert _cli(root, "memories") == []
    _cli(root, "delete", first, "--confirmed")
    assert _cli(root, "drafts") == []
    remaining = _cli(root, "sessions")
    assert len(remaining) == 1 and remaining[0]["mode"] == "routine"
    for file in root.iterdir():
        if file.is_file():
            blob = file.read_bytes()
            assert all(_CANARY.encode(encoding) not in blob for encoding in ("utf8", "utf-16le"))
    assert not any(key.split(".")[0] in {"screen_control", "local_llama"} for key in sys.modules)
    return {
        "scope": "Three spawned HWND_MESSAGE hosts, no display, no UIA. Scripted WinEvents below the foreground gate.",
        "limits": "Sequential handshake. No foreground recording permission, human actor, power loss or throughput claim.",
        "episodes": [a, b, c],
        "checks_per_episode": [
            "owner_pid_tid_birth",
            "version_mismatch_refused",
            "hidden_foreground_refused",
            "ordered_events",
            "unknown_actor",
            "password_refused",
        ],
        "candidates_after_each_learn": [0, 2, 4],
        "support": support,
        "automatically_published": 0,
        "remaining_sessions_after_group_delete": len(remaining),
        "remaining_candidates": 0,
        "persisted_canary": False,
    }


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("run with assertions enabled")
    parser = argparse.ArgumentParser()
    parser.add_argument("--output", type=Path, required=True)
    path = parser.parse_args().output
    if path.exists():
        raise FileExistsError
    with TemporaryDirectory() as folder:
        data = run(Path(folder) / "library")
    with path.open("x", encoding="utf8") as out:
        json.dump(data, out, indent=2)
        out.write("\n")
    print(data)
