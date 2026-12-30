"""Only generated geometric observations and public tracking metadata."""

from hashlib import sha256
import json
from pathlib import Path

import cv2 as cv
import numpy as np
import pytest

from track_replay import replay


@pytest.fixture()
def attempt(tmp_path, monkeypatch):
    from freefall.perception.regions_fast import discover
    from freefall.perception.semantic import SemanticStream

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[2] / "semantic_perception"))
    from referent import Reference

    folder = tmp_path / "trial"
    folder.mkdir()
    manifest = b'{"snapshot_interval":1,"snapshot_format":"png"}'
    (tmp_path / "manifest.json").write_bytes(manifest)
    rows = [dict(event="selection", manifest_sha256=sha256(manifest).hexdigest())]
    stream = SemanticStream("window", max_gap_ms=250, detector=discover)
    ref = Reference({"entity": "folder"}, lambda **row: rows.append(row))
    lifts = [0, 0, 15, 32, 52, 52, 52, 32, 15, 0, 0, 0, 0, 0, 0, 0, 0, 0, 0]
    for seq, lift in enumerate(lifts + [0] * 3 + lifts * 2):
        image = np.full((240, 440, 3), 39, np.uint8)
        if lift:
            cv.circle(image, (100, 160), 9, (218, 139, 98), -1)
        for x, y in [(100, 160 - lift), (220, 160), (340, 160)]:
            cv.rectangle(image, (x - 26, y - 22), (x + 26, y + 22), (170, 80, 216), -1)
        if seq >= 53:
            image.fill(39)
        ms = seq * 55.0 + (300 if seq >= 37 else 0)
        state = stream.feed(image, ms)
        if 14 <= seq < 17:
            state["objects"].append(dict(text="Choose a folder", evidence={"text": {"ms": ms}}))
        ref.observe(image, state)
        assert cv.imwrite(str(folder / f"capture-{seq:05d}.png"), image)
        rows.append(dict(event="frame", seq=seq, epoch=state["epoch"], ms=ms, bgr_sha256=sha256(image).hexdigest()))
    rows.append(dict(event="end"))
    return folder, rows


def run(attempt):
    folder, rows = attempt
    (folder / "trace.jsonl").write_text("".join(json.dumps(row) + "\n" for row in rows), encoding="utf8")
    return replay(folder)


def test_sparse_observations_reproduce_reset_and_falling_cue(attempt):
    result = run(attempt)
    assert result["aligned"] and result["differences"] == {}
    assert 0 < result["references"] < result["frames"] == 60
    assert result["losses"] == {"cue_end": 1, "epoch": 1, "interrupted": 1}
    assert "folder" not in json.dumps(result)
    assert len(result["windows"]) == 3
    assert result["windows"][-1]["empty"] and result["windows"][-1]["after"]


@pytest.mark.parametrize("fault", ["target", "relation", "tracks", "reason", "armed", "missing_row", "track_id"])
def test_result_fields_are_compared_but_cannot_drive_tracking(attempt, fault):
    row = next(r for r in attempt[1] if r["event"] == "reference_track" and r["target"])
    if fault == "missing_row":
        attempt[1].remove(row)
    elif fault == "tracks":
        row["tracks"][0]["box"][0] += 1
    elif fault == "track_id":
        row["tracks"][0]["id"] = True
        fault = "tracks"
    elif fault == "relation":
        row["relation"]["id"] += 1
    elif fault == "armed":
        row["armed"] = not row["armed"]
    else:
        row[fault] = "private"
    out = run(attempt)
    assert not out["aligned"] and out["differences"] == {fault: 1}
    assert out["first_differences"] == [row["seq"]]
    assert "private" not in json.dumps(out)


@pytest.mark.parametrize(
    "fault",
    [
        "manifest",
        "interval",
        "missing",
        "extra",
        "jpeg",
        "changed",
        "digest",
        "time",
        "seq",
        "epoch",
        "duplicate",
        "end",
    ],
)
def test_reject_bad_provenance_or_alignment(attempt, fault):
    folder, rows = attempt
    image = folder / "capture-00001.png"
    frame = next(r for r in rows if r["event"] == "frame" and r["seq"] == 1)
    if fault == "manifest":
        rows[0]["manifest_sha256"] = "0" * 64
    elif fault == "interval":
        manifest = b'{"snapshot_interval":2,"snapshot_format":"png"}'
        (folder.parent / "manifest.json").write_bytes(manifest)
        rows[0]["manifest_sha256"] = sha256(manifest).hexdigest()
    elif fault == "missing":
        image.unlink()
    elif fault == "extra":
        (folder / "capture-00099.png").write_bytes(image.read_bytes())
    elif fault == "jpeg":
        image.write_bytes(cv.imencode(".jpg", cv.imread(str(image)))[1].tobytes())
    elif fault == "changed":
        image.write_bytes((folder / "capture-00004.png").read_bytes())
    elif fault == "digest":
        del frame["bgr_sha256"]
    elif fault == "duplicate":
        rows.insert(1, rows[1])
    elif fault == "end":
        rows.pop()
    else:
        frame[{"epoch": "epoch", "time": "ms", "seq": "seq"}[fault]] = 0
    with pytest.raises(ValueError):
        run(attempt)
