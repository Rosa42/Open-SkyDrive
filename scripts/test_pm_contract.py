import json
from dataclasses import replace

import pytest

from procedural_memory.contract import Draft, Pattern, Profile


def example():
    return Profile("sample.exe/window", "v1", "submit", ("Quantity",), ("Run",),
                   {name: name.title() for name in ("idle", "checking", "valid", "invalid", "ready")})


def test_frozen_profile_and_roundtrip(tmp_path):
    p = example()
    data = dict(scope=p.scope, version=p.version, goal=p.goal, fields=p.fields, buttons=p.buttons, states=dict(p.states))
    path = tmp_path / "app.json"
    path.write_text(json.dumps(data), "utf-8")
    assert Profile.load(path) == p and p.key != replace(p, version="v2").key
    with pytest.raises(TypeError):
        p.states["idle"] = "Other"
    for kw in (dict(buttons=("Run", "rUN")), dict(fields=("Ｒun",)), dict(fields=("secret@example.com",)),
               dict(scope="*"), dict(states={}), dict(buttons=()), dict(version="../x"), dict(fields=("Password",))):
        with pytest.raises(ValueError):
            replace(p, **kw)


def test_draft_and_pattern_limits():
    pattern = Pattern("program", (0,), 0, "valid", "any")
    pattern.check(example())
    assert Pattern.decode(pattern.encode()) == pattern
    assert len(pattern.key) == 32
    for kw in (dict(button=True), dict(fields=(1, 1)), dict(kind="script"), dict(when="invented"),
               dict(kind="guard"), dict(fields=(11,)), dict(wait_for="ignore")):
        with pytest.raises(ValueError):
            replace(pattern, **kw)
    with pytest.raises(ValueError):
        replace(pattern, button=1).check(example())
    with pytest.raises(ValueError):
        Pattern.decode(pattern.encode()+" ")
    for sources in [(), ("a"*32, "a"*32), ("user@example.org",)]:
        with pytest.raises(ValueError):
            Draft(example().key, pattern, sources)
