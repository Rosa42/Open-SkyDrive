"""Snapshot work is bounded, ordered and accountable even on shutdown."""

from threading import Event

import cv2 as cv
import numpy as np
import pytest

from run_local import snapshots


def test_lossless_diagnostic_retains_exact_redacted_pixels_once(tmp_path):
    frame = np.random.default_rng(176).integers(0, 256, (64, 79, 3), dtype=np.uint8)
    frame[:14] = 0
    frozen = frame.copy()
    with snapshots(tmp_path, 81, lossless=True) as save:
        save(23, frame)
        frame[:] = 0
    path = tmp_path / "capture-00023.png"
    assert list(tmp_path.iterdir()) == [path]
    assert np.array_equal(cv.imdecode(np.frombuffer(path.read_bytes(), np.uint8), cv.IMREAD_COLOR), frozen)


def test_snapshots_keep_only_requested_redacted_pixels_in_original_order(tmp_path):
    frame = np.arange(21 * 36 * 3, dtype=np.uint8).reshape(21, 36, 3)
    with snapshots(tmp_path, 81) as save:
        expected = {}
        for seq in (2, 8, 9):
            frame[0:6] = seq
            save(seq, frame)
            expected[f"capture-{seq:05d}.jpg"] = cv.imencode(".jpg", frame, [cv.IMWRITE_JPEG_QUALITY, 81])[1].tobytes()
        frame[:] = 0
    assert {p.name: p.read_bytes() for p in tmp_path.iterdir()} == expected


def test_only_one_copy_can_be_in_flight_and_encoding_is_off_the_capture_path(tmp_path, monkeypatch):
    entered, finish = Event(), Event()
    results = []

    def encode(_, image, settings):
        entered.set()
        assert finish.wait(3)
        results.append(int(image[0, 0]))
        return True, np.array(results, dtype=np.uint8)

    monkeypatch.setattr(cv, "imencode", encode)
    frame = np.array([[11]], dtype=np.uint8)
    with snapshots(tmp_path, 90) as save:
        save(1, frame)
        assert entered.wait(2)
        frame[:] = 12
        finish.set()
        save(2, frame)
    assert results == [11, 12]


@pytest.mark.parametrize("again", [False, True])
def test_failed_encode_surfaces_before_another_write_or_before_settlement(tmp_path, monkeypatch, again):
    calls = []

    def broken(*args):
        calls.append(1)
        return False, None

    monkeypatch.setattr(cv, "imencode", broken)
    with pytest.raises(RuntimeError, match="snapshot encoding failed"):
        with snapshots(tmp_path, 90) as save:
            save(1, np.zeros((2, 2), np.uint8))
            if again:
                save(2, np.zeros((2, 2), np.uint8))
    assert calls == [1] and not list(tmp_path.iterdir())


def test_do_not_lose_last_write_failure(tmp_path):
    with pytest.raises(OSError):
        with snapshots(tmp_path / "missing", 75) as save:
            save(1, np.zeros((12, 10, 3), np.uint8))
