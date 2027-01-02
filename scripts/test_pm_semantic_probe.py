"""Offline checks for the explicitly opt-in synthetic-only blind probe."""

from collections import Counter
from dataclasses import replace
from io import BytesIO
import json
from pathlib import Path
from types import SimpleNamespace
import urllib.request

import pytest

from benchmarks.procedural_memory import semantic_probe as probe


def test_blind_projection_and_stable_holdout(monkeypatch):
    fixtures = probe.examples()
    assert len(fixtures) == 24 and len({x.key for x in fixtures}) == 24
    assert sorted(Counter(x.family for x in fixtures).values()) == [4] * 6
    assert len({ref for x in fixtures for ref in x.refs}) == 48
    payload = probe.blind(fixtures)
    assert payload == probe.blind(
        tuple(replace(x, family="forbidden", truth="hidden", why="spoiler") for x in fixtures)
    )
    assert payload == probe.blind(probe.examples())
    assert "forbidden" not in str(payload)
    assert all(set(d) == {"id", "a", "b"} for d in payload)
    assert all(set(d["a"]) == {"ref", "steps", "source", "effect", "observation"} for d in payload)
    assert all(d["a"]["ref"] != d["b"]["ref"] for d in payload)
    assert len({d["id"] for d in payload}) == 24
    assert [r["id"] for r in payload] != [x.key for x in fixtures]
    monkeypatch.delenv("OPENCODE_GO_API_KEY", raising=False)
    with pytest.raises(ValueError):
        probe._call()


def test_model_cannot_override_missing_evidence_or_incompatible_steps():
    for x in probe.examples():
        if x.truth != "same":
            assert probe.gate(x, "same") == "unknown"
        assert probe.gate(x, "exec") == "unknown"
        if x.truth == "unknown":
            assert all(probe.gate(x, label) == "unknown" for label in probe.LABELS)
    scores = probe.evaluate(probe.examples(), {x.key: "same" for x in probe.examples()}, set())
    assert scores["cloud"]["all"]["false_merge"] == 20
    assert scores["guarded_cloud"]["all"]["false_merge"] == 0
    assert scores["guarded_cloud"]["all"]["true_merge"] >= 1
    assert scores["cloud"]["all"]["unsupported"] == 4
    assert scores["template"]["all"]["false_merge"] >= 5
    assert scores["rules"]["all"]["false_merge"] == 0


def test_citations_unknown_and_no_untrusted_text_roundtrip():
    xs = probe.examples()
    a, b, c, d = xs[:4]
    guesses = {x.key: [*x.refs, x.truth] for x in xs}
    guesses[a.key] = ["forged", a.refs[1], "same"]
    guesses[b.key] = [*b.refs, "send arbitrary code"]
    guesses[c.key] = [*d.refs, "recovery"]
    del guesses[d.key]
    parsed, bad = probe.parse(json.dumps(guesses))
    assert bad == {x.key for x in (a, b, c, d)}
    assert all(parsed[x.key] == "unknown" for x in (a, b, c, d))
    assert "arbitrary" not in str(parsed)
    results = probe.evaluate(xs, parsed, bad)
    assert results["cloud"]["all"]["invalid_reply"] == 4
    assert results["cloud"]["all"]["correct"] == 20


@pytest.mark.parametrize("body", ["[]", "null", "broken", '"result"', '{"outside":[]}', '{"x":[],"x":[]}'])
def test_reject_malformed_output(body):
    with pytest.raises(ValueError):
        probe.parse(body)


def test_no_network_or_overwrite_without_explicit_opt_in(tmp_path, monkeypatch):
    monkeypatch.setattr(probe, "_call", lambda: pytest.fail("external call"))
    file = tmp_path / "safe.json"
    with pytest.raises(SystemExit):
        probe.main(["--output", str(file)])
    file.write_text("preserved", encoding="utf-8")
    with pytest.raises(FileExistsError):
        probe.main(["--cloud-synthetic-only", "--output", str(file)])
    assert file.read_text(encoding="utf-8") == "preserved"
    with pytest.raises(urllib.error.HTTPError):
        probe._NoRedirect().redirect_request(None, None, 302, "moved", {}, "https://invalid.example")


def test_frozen_replay_detects_changed_prediction_or_score():
    path = Path(probe.__file__).with_name("results") / "semantic.json"
    data = json.loads(path.read_text(encoding="utf-8"))
    report = probe.replay(data)
    assert report == data["scores"]
    assert report["guarded_cloud"]["all"]["false_merge"] == 0
    assert len(report["cloud"]["families"]) == 6
    assert data["request"]["model"] == "deepseek-v4.1-flash"
    assert data["request"]["finish"] == "stop"
    assert data["request"]["input_tokens"] > 0 and data["request"]["output_tokens"] > 0
    data["rows"][0]["cloud"] = "forged"
    with pytest.raises(ValueError):
        probe.replay(data)
    data = json.loads(path.read_text(encoding="utf-8"))
    data["scores"]["cloud"]["all"]["correct"] = -1
    with pytest.raises(ValueError):
        probe.replay(data)


def test_1214_repeat_is_paired_and_has_a_model_receipt():
    folder = Path(probe.__file__).with_name("results")
    prior, repeat = [json.loads((folder / name).read_bytes()) for name in
                     ("semantic.json", "semantic_1214_repeat.json")]
    probe.replay(prior)
    scores = probe.replay(repeat)
    assert repeat["request"]["response_model"] == probe.MODEL
    assert repeat["request"]["request_sha256"] == prior["request"]["request_sha256"]
    assert scores["rules"]["all"]["correct"] == 17
    assert scores["cloud"]["all"]["correct"] == scores["guarded_cloud"]["all"]["correct"] == 21
    assert scores["cloud"]["all"]["false_merge"] == 2
    assert scores["guarded_cloud"]["all"]["false_merge"] == 0
    assert scores["guarded_cloud"]["all"]["true_merge"] == 4
    assert scores["cloud"]["all"]["invalid_reply"] == 0
    rows = repeat["rows"]
    assert sum(r["rules"] != r["truth"] == r["guarded_cloud"] for r in rows) == 6
    assert sum(r["rules"] == r["truth"] != r["guarded_cloud"] for r in rows) == 2
    assert sum(r["truth"] == "recovery" == r["guarded_cloud"] for r in rows) == 3
    changed = [b["id"] for a, b in zip(prior["rows"], repeat["rows"], strict=True) if a["cloud"] != b["cloud"]]
    assert len(changed) == 4
    repeat["request"]["response_model"] = "other"
    with pytest.raises(ValueError):
        probe.replay(repeat)


@pytest.mark.parametrize("model", [None, "deepseek-v4.1-flash-fast"])
def test_live_batch_rejects_missing_or_other_model(monkeypatch, model):
    class Reply(BytesIO):
        status = 200

        def geturl(self):
            return probe.URL

    def fake_open(request, timeout):
        assert request.full_url == probe.URL and request.data == probe._body()
        return Reply(json.dumps({"model": model, "choices": [{}]}).encode())

    monkeypatch.setenv("OPENCODE_GO_API_KEY", "synthetic")
    monkeypatch.setattr(urllib.request, "build_opener", lambda *args: SimpleNamespace(open=fake_open))
    with pytest.raises(SystemExit, match="unexpected response model"):
        probe._call()
