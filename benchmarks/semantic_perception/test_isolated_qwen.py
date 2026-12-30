"""No network, desktop, credentials or subprocesses."""

from pathlib import Path
from types import SimpleNamespace

import numpy as np
import pytest
import local_llama as ll

import isolated_qwen as iq
import run_local


def test_no_extra_hash_on_default_jpeg_path_and_lossless_hash_is_raw():
    frame = np.arange(72, dtype=np.uint8).reshape(4, 6, 3)
    import hashlib
    assert run_local.frame_digest(frame, False) == {}
    assert run_local.frame_digest(frame, True) == {"bgr_sha256": hashlib.sha256(frame.tobytes()).hexdigest()}


@pytest.mark.parametrize("mode", ["private-default", "private-no-cache"])
@pytest.mark.parametrize("fault", ["ok", "crash", "foreign", "deadline", "raised", "inference_timeout"])
def test_private_launch_is_local_owned_and_reversible(tmp_path, monkeypatch, mode, fault):
    original = ll.PORT, ll.KEY, ll.LOG, ll.PID
    calls = []
    exited = []
    connected = []
    clock = iter([1, 130] if fault == "deadline" else range(500))
    monkeypatch.setattr(iq, "monotonic", lambda: next(clock))
    monkeypatch.setattr(iq, "sleep", lambda _: None)
    monkeypatch.setattr(iq, "_port", lambda: 41234)
    monkeypatch.setattr(iq, "_root", lambda: tmp_path)
    monkeypatch.setattr(iq, "_listener", lambda port: 52 if fault == "foreign" else 53)
    monkeypatch.setattr(ll, "online", lambda: connected.append(ll.PORT) or True)
    monkeypatch.setenv("LLAMA_ARG_CACHE_RAM", "15")
    monkeypatch.setenv("UNRELATED_API_KEY", "placeholder")

    def spawn(args, **kw):
        calls.append((args, kw))
        return SimpleNamespace(pid=53, poll=lambda: 3 if fault == "crash" else None,
                               terminate=lambda: exited.append("terminate"), wait=lambda timeout: exited.append("wait"))

    monkeypatch.setattr(iq.subprocess, "Popen", spawn)

    def trial():
        with iq.private_planner(mode) as pid:
            assert fault in ("ok", "raised", "inference_timeout")
            assert pid == 53 and ll.PORT == 41234 and ll.KEY.parent.parent == tmp_path
            assert ll.KEY.is_file() and ll.KEY != original[1]
            assert (ll.LOG, ll.PID) == original[2:]
            if fault == "raised":
                raise RuntimeError("fixture failure")
            if fault == "inference_timeout":
                raise TimeoutError("planner request")

    if fault == "ok":
        trial()
    elif fault == "inference_timeout":
        with pytest.raises(TimeoutError, match="planner request"):
            trial()
    else:
        with pytest.raises(RuntimeError):
            trial()
    assert (ll.PORT, ll.KEY, ll.LOG, ll.PID) == original
    assert list(tmp_path.iterdir()) == []
    assert len(calls) == 1
    args, kw = calls[0]
    assert not {"LLAMA_ARG_CACHE_RAM", "UNRELATED_API_KEY"}.intersection(kw["env"])
    assert args[args.index("--host") + 1] == "127.0.0.1"
    assert args[args.index("--port") + 1] == "41234"
    assert Path(args[args.index("--api-key-file") + 1]).parent.parent == tmp_path
    assert ("--cache-ram" in args) is (mode == "private-no-cache")
    if mode == "private-no-cache":
        assert args[-2:] == ["--cache-ram", "0"]
    assert exited == ([] if fault == "crash" else ["terminate", "wait"])
    assert connected == ([41234] if fault in ("ok", "raised", "inference_timeout") else [])


def test_invalid_mode_never_launches(monkeypatch):
    monkeypatch.setattr(iq.subprocess, "Popen", lambda *a, **kw: pytest.fail("unexpected launch"))
    with pytest.raises(ValueError):
        with iq.private_planner("resident"):
            pytest.fail("invalid mode")
