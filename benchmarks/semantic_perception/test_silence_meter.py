"""An actual run of silent PCM after a short burst, independent of application and dispatch."""

import numpy as np
import pytest

from arena_audio import _Decoder, RATE
from speech_context import SpeechContext


class Stream:
    def __init__(self):
        self.calls = 0
        self.closed = False
        self.ready = False

    def accept_waveform(self, rate, samples):
        assert not self.closed and rate == RATE
        self.calls += len(samples)
        self.ready = True

    def input_finished(self):
        assert not self.closed
        self.closed = self.ready = True


class Model:
    def __init__(self):
        self.result = ""
        self.delayed = ""
        self.streams = []
        self.endpoint = False

    def create_stream(self):
        self.streams.append(Stream())
        return self.streams[-1]

    def is_ready(self, stream):
        return stream.ready

    def decode_stream(self, stream):
        assert stream.ready
        stream.ready = False

    def get_result(self, stream):
        return self.delayed if stream.closed else self.result

    def is_endpoint(self, stream):
        return self.endpoint

    def reset(self, stream):
        self.endpoint = False


class Driver:
    def __init__(self):
        self.rows = []
        self.model = Model()
        self.d = _Decoder(self.model, self.rows.append)
        self.t = 1000

    def emit(self, n, level=0, *, gap=0, flags=0):
        packet = np.full(RATE // 100, level, dtype=np.int16).tobytes()
        for i in range(n):
            self.d.feed(self.t, flags if not i else 0, packet, False)
            self.t += 10 + gap


def test_clock_is_reported_only_on_the_native_endpoint():
    d = Driver()
    d.emit(10, 4000)
    d.emit(139)
    d.emit(1)
    d.emit(40)
    assert not d.model.streams[0].closed
    assert len(d.rows) == 1 and d.rows[0]["kind"] == "onset"
    d.model.endpoint = True
    d.emit(1)
    assert d.rows[-1]["timing_only_quiet_ms"] == 2500
    assert d.rows[-1]["end_ms"] == 2910
    assert d.rows[-1]["kind"] == "final" and not d.rows[-1]["text"]
    d.emit(10, 4000)
    d.model.endpoint = True
    d.emit(1)
    assert "timing_only_quiet_ms" not in d.rows[-1]


def test_late_revision_after_silence_keeps_original_id_and_transcript():
    d = Driver()
    d.emit(8, 1000)
    d.emit(160)
    d.model.result = "stop"
    d.emit(1, 4000)
    d.model.endpoint = True
    d.emit(1)
    assert [(e["kind"], e["utterance_id"], e["revision"], e["text"]) for e in d.rows] == [
        ("onset", 1, 1, ""),
        ("partial", 1, 2, "stop"),
        ("final", 1, 3, "stop"),
    ]
    assert d.rows[-1]["timing_only_quiet_ms"] == 2480
    assert "timing_only_quiet_ms" not in d.rows[-2]
    assert not d.model.streams[0].closed
    speech = SpeechContext()
    speech.update(d.rows)
    assert speech.current.text == "stop"


@pytest.mark.parametrize(
    "case",
    [
        "energy",
        "long",
        "jump",
        "gap",
        "partial",
        "int16",
        "partial_lost",
        "short",
        "early_clock",
        "offset",
        "reverse",
        "jitter",
        "last_nonzero",
        "barely_short",
    ],
)
def test_invalid_evidence_no_measurement(case):
    d = Driver()
    d.emit(1, 3000, gap=3 if case == "early_clock" else 0)
    d.emit(41 if case == "long" else 9, 3000)
    if case in ("partial", "partial_lost"):
        d.model.result = "Wait"
        d.emit(2)
        if case == "partial_lost":
            d.model.result = ""
    if case in ("energy", "int16"):
        d.emit(180, -32768 if case == "int16" else 1)
    elif case in ("offset", "reverse", "jitter", "barely_short"):
        shift = {"offset": 8, "reverse": -2, "jitter": 0.15, "barely_short": 0.03}[case]
        for _ in range(70 if case == "barely_short" else 97):
            d.emit(1, gap=shift)
            d.emit(1, gap=-shift)
    elif case == "gap":
        d.emit(50)
        d.emit(167, flags=1)
    elif case == "jump":
        d.emit(170, gap=1)
    elif case == "short":
        d.emit(115)
    elif case == "last_nonzero":
        d.emit(120)
        d.emit(1, 1)
        d.emit(180)
    else:
        d.emit(196)
    d.model.endpoint = True
    d.emit(1)
    assert not d.model.streams[0].closed
    assert all("timing_only_quiet_ms" not in r for r in d.rows)
