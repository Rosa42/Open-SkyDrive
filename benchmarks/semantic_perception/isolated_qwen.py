"""Benchmark process only. The resident server and its files stay untouched."""

from contextlib import contextmanager
from pathlib import Path
import secrets
import socket
import subprocess
from tempfile import TemporaryDirectory
from time import monotonic, sleep

import local_llama as ll


def _port():
    with socket.socket(socket.AF_INET, socket.SOCK_STREAM) as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def _listener(port):
    import psutil

    ids = [c.pid for c in psutil.net_connections(kind="tcp4") if c.status == "LISTEN"
           and c.laddr == ("127.0.0.1", port)]
    if not ids:
        return None
    return ids[0] if len(ids) == 1 and ids[0] else -1


def _root():
    from freefall.private_dir import ensure_private_dir

    root = ll.DATA.parent / "arena-isolated"
    ensure_private_dir(root, "Arena benchmark planner")
    return root


@contextmanager
def private_planner(mode):
    """Run once in the foreground driver, before any planner threads are started."""
    if mode not in ("private-default", "private-no-cache") or ll.HOST != "127.0.0.1":
        raise ValueError("expected a private loopback mode")
    port = _port()
    if port == ll.PORT:
        raise RuntimeError("planner port collision")
    original = ll.PORT, ll.KEY
    with TemporaryDirectory(dir=_root()) as folder:
        key = Path(folder) / "trial.key"
        with key.open("x", encoding="ascii") as f:
            f.write(secrets.token_urlsafe(32) + "\n")
        args, env = ll.server_options(port, key)
        if mode == "private-no-cache":
            args.extend(["--cache-ram", "0"])
        process = subprocess.Popen(
            args, cwd=ll.EXE.parent, env=env, stdin=subprocess.DEVNULL, stdout=subprocess.DEVNULL,
            stderr=subprocess.DEVNULL, creationflags=getattr(subprocess, "CREATE_NO_WINDOW", 0),
        )
        try:
            ll.PORT, ll.KEY = port, key
            deadline = monotonic() + 100
            while monotonic() < deadline:
                if process.poll() is not None:
                    raise RuntimeError("private planner stopped at startup")
                listener = _listener(port)
                if listener is not None:
                    if listener != process.pid or process.poll() is not None:
                        raise RuntimeError("unexpected private planner listener")
                    try:
                        ready = ll.online()
                    except (BlockingIOError, socket.timeout):
                        ready = False
                    if ready:
                        yield process.pid
                        return
                sleep(0.3)
            raise RuntimeError("private planner startup timeout")
        finally:
            ll.PORT, ll.KEY = original
            if process.poll() is None:
                process.terminate()
                process.wait(timeout=10)
