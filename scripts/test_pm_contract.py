import json
from dataclasses import replace

import pytest

from procedural_memory.contract import Draft, Pattern, Profile


def example():
    return Profile(
        "sample.exe/window",
        "v1",
        "submit",
        ("Quantity",),
        ("Run",),
        {name: name.title() for name in ("idle", "checking", "valid", "invalid", "ready")},
    )


def test_frozen_profile_and_roundtrip(tmp_path):
    p = example()
    data = dict(
        scope=p.scope, version=p.version, goal=p.goal, fields=p.fields, buttons=p.buttons, states=dict(p.states)
    )
    path = tmp_path / "app.json"
    path.write_text(json.dumps(data), "utf-8")
    assert Profile.load(path) == p and p.key != replace(p, version="v2").key
    with pytest.raises(TypeError):
        p.states["idle"] = "Other"
    for kw in (
        dict(buttons=("Run", "rUN")),
        dict(fields=("Ｒun",)),
        dict(fields=("secret@example.com",)),
        dict(scope="*"),
        dict(states={}),
        dict(buttons=()),
        dict(version="../x"),
        dict(fields=("Password",)),
    ):
        with pytest.raises(ValueError):
            replace(p, **kw)


def test_draft_and_pattern_limits():
    pattern = Pattern("program", (0,), 0, "valid", "any")
    pattern.check(example())
    assert Pattern.decode(pattern.encode()) == pattern
    assert len(pattern.key) == 32
    for kw in (
        dict(button=True),
        dict(fields=(1, 1)),
        dict(kind="script"),
        dict(when="invented"),
        dict(kind="guard"),
        dict(fields=(11,)),
        dict(wait_for="ignore"),
    ):
        with pytest.raises(ValueError):
            replace(pattern, **kw)
    with pytest.raises(ValueError):
        replace(pattern, button=1).check(example())
    with pytest.raises(ValueError):
        Pattern.decode(pattern.encode() + " ")
    for sources in [(), ("a" * 32, "a" * 32), ("user@example.org",)]:
        with pytest.raises(ValueError):
            Draft(example().key, pattern, sources)


def test_disabled_memory_preserves_model_payload_bytes():
    """Captured on f60200a's unmodified selection/planning path with mocked transport."""
    from hashlib import sha256
    from unittest.mock import patch
    from screen_control import loop, workflow
    from screen_control.scene import Element

    field = Element("Input", "edit", (0, 0, 1, 1), (3,))
    cases = [
        (
            loop.choose,
            (loop.Step("set", "Input", "abc"), (field,)),
            '{"id": 1}',
            "90a080b6edf75416e9598aa4c0ded00ebf7d9434887ebc790da0662d4bb5ad35",
        ),
        (
            workflow.propose,
            ("Task", ["Alpha", "Bravo"]),
            '{"order":[2,1]}',
            "376de745c712e3e0866d0c4582ceead3424b0bf4166ba952b81e0d5dfd93fd99",
        ),
    ]
    for target, args, response, expected in cases:
        choice = {"choices": [{"finish_reason": "stop", "message": {"content": response}}]}
        with patch("local_llama.ensure_server"), patch("local_llama.request", return_value=choice) as sent:
            target(*args)
        body = json.dumps(sent.call_args.args, ensure_ascii=False).encode()
        assert sha256(body).hexdigest() == expected
