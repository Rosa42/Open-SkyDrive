"""Synthetic tests. Pass --smoke explicitly for audible, local Windows speech in a new browser."""

import base64
import io
import json
import os
from pathlib import Path
import subprocess
import sys
import unittest
import wave

import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from arena_audio import ArenaAudio, RATE, _Decoder, _now, load_recognizer  # noqa: E402
from speech_context import SpeechContext, state_at_onset  # noqa: E402


class _Stream:
    def accept_waveform(self, rate, samples):
        assert rate == RATE and samples.dtype == np.float32


class _Model:
    def __init__(self):
        self.reply = ""
        self.endpoint = False
        self.ready = False

    def create_stream(self):
        return _Stream()

    def is_ready(self, _):
        return self.ready

    def decode_stream(self, _):
        self.ready = False

    def get_result(self, _):
        return self.reply

    def is_endpoint(self, _):
        return self.endpoint

    def reset(self, _):
        self.endpoint = False


class TestAudio(unittest.TestCase):
    def setUp(self):
        self.model = _Model()
        self.events = []
        self.d = _Decoder(self.model, self.events.append)
        self.pcm = np.full(160, 1500, np.int16).tobytes()

    def test_gap_reports_relative_device_step_without_authorizing_continuity(self):
        for delta in (0, 160, 320, -640):
            events = []
            decoder = _Decoder(self.model, events.append)
            decoder.feed(1000, 0, self.pcm, False, 640)
            decoder.feed(1020, 0, self.pcm, False, 640 + delta)
            self.assertEqual(len(events), 1)
            self.assertEqual(events[0]["kind"], "gap")
            self.assertEqual(events[0]["boundary"], dict(
                flagged=False, offset_ms=10, device_step=delta, prior_pcm_frames=160
            ))
            self.assertIsNone(decoder.onset)

    def test_device_counter_never_bridges_unreliable_clock_or_queue_loss(self):
        self.d.feed(1000, 0, self.pcm, False, 400)
        self.d.feed(1010, 4, self.pcm, False, 560)
        self.d.feed(1110, 0, self.pcm, False, 2160)
        self.d.feed(1120, 0, self.pcm, True, 2320)
        self.d.feed(1130, 1, self.pcm, False, 2480)
        self.assertEqual([e["reason"] for e in self.events], [
            "unreliable_clock", "queue_overrun", "discontinuity"
        ])
        self.assertEqual(self.events[-1]["boundary"], dict(
            flagged=True, offset_ms=0, device_step=160, prior_pcm_frames=160
        ))

    def test_acoustic_observer_only_receives_its_original_four_fields(self):
        calls = []
        session = ArenaAudio(None, self.model)
        def consume(*args):
            calls.append(args)
            session._stop.set()
        observer = type("Observer", (), {"feed": staticmethod(consume)})
        session.acoustic_observer = observer()
        session._send(1000, 8432, 0, self.pcm)
        session._transcribe()
        self.assertIsNone(session._failure)
        self.assertEqual(calls, [(1000, 0, self.pcm, False)])

    def test_energy_timestamp_and_revision(self):
        for t in [1000, 1010, 1020]:
            self.d.feed(t, 0, self.pcm, False)
        self.assertEqual(self.events[0]["t0_ms"], 1000)
        self.assertEqual(self.events[0]["end_ms"], 1030)
        self.model.ready, self.model.reply = True, "first"
        self.d.feed(1030, 0, self.pcm, False)
        self.model.ready, self.model.reply, self.model.endpoint = True, "second", True
        self.d.feed(1040, 0, self.pcm, False)
        self.assertEqual([e["kind"] for e in self.events], ["onset", "partial", "partial", "final"])
        self.assertEqual([e["revision"] for e in self.events], [1, 2, 3, 4])
        self.assertTrue(all(e["utterance_id"] == 1 and e["t0_ms"] == 1000 for e in self.events))
        self.assertEqual(self.events[-1]["text"], "second")

    def test_contiguous_packets_rounding_down_less_than_one_sample(self):
        for delta, expected in ((-0.021, 1040), (-0.063, 1039.937), (0.02, 1040.02)):
            events = []
            decoder = _Decoder(self.model, events.append)
            for t in [1000, 1010, 1020]:
                decoder.feed(t, 0, self.pcm, False)
            self.model.ready, self.model.reply, self.model.endpoint = True, "done", True
            decoder.feed(1030, 0, self.pcm, False)
            for t in [1040, 1050, 1060]:
                decoder.feed(t + delta, 0, self.pcm, False)
            self.assertEqual([e["kind"] for e in events[-2:]], ["final", "onset"])
            self.assertAlmostEqual(events[-1]["t0_ms"], expected)
            context = SpeechContext()
            context.update(events)
            self.assertFalse(context.ready)
            self.assertEqual(context.confirmed_before_onset is not None, expected >= 1040)

    def test_glitches_cancel_old_state(self):
        for t in [1000, 1010, 1020]:
            self.d.feed(t, 0, self.pcm, False)
        old_stream = self.d.stream
        self.d.feed(1100, 0, self.pcm, False)
        self.assertIsNot(old_stream, self.d.stream)
        self.assertIsNone(self.d.onset)
        self.d.feed(1110, 4, self.pcm, False)
        self.d.feed(1120, 0, self.pcm, True)
        self.assertEqual(
            [e["reason"] for e in self.events if e["kind"] == "gap"],
            ["discontinuity", "unreliable_clock", "queue_overrun"],
        )

    def test_discontinuity_diagnostics_distinguish_flags_from_missing_time(self):
        self.d.feed(1000, 0, self.pcm, False)
        self.d.feed(1010, 1, self.pcm, False)
        self.d.feed(1050, 0, self.pcm, False)
        self.d.feed(float("nan"), 4, self.pcm, False)
        self.assertEqual([e["kind"] for e in self.events], ["gap"] * 3)
        self.assertEqual(self.events[0]["boundary"], {"flagged": True, "offset_ms": 0})
        self.assertEqual(self.events[1]["boundary"], {"flagged": False, "offset_ms": 30})
        self.assertNotIn("boundary", self.events[2])
        json.dumps(self.events, allow_nan=False)

    def test_decoder_diagnostics_are_relative_to_the_packet_end(self):
        from unittest.mock import patch

        self.model.ready, self.model.reply, self.model.endpoint = True, "ready", True
        with patch("arena_audio._now", side_effect=[1034, 1062, 1063, 1064]):
            self.d.feed(1000, 0, self.pcm, False)
        self.assertEqual([e["kind"] for e in self.events], ["partial", "final"])
        self.assertEqual(self.events[1]["decode"], {"start_age_ms": 24, "compute_ms": 28})
        self.assertEqual(self.events[1]["end_ms"], 1010)

    def test_asr_without_reliable_onset_stays_unknown(self):
        self.model.ready, self.model.reply = True, "soft"
        self.d.feed(2000, 0, bytes(320), False)
        for t in [2010, 2020, 2030]:
            self.d.feed(t, 0, self.pcm, False)
        self.model.ready, self.model.endpoint = True, True
        self.d.feed(2040, 0, self.pcm, False)
        self.assertEqual([e["kind"] for e in self.events], ["partial", "final"])
        self.assertTrue(all(e["t0_ms"] is None and e["utterance_id"] == 1 for e in self.events))

    def test_output_overrun_disables_delivery(self):
        a = ArenaAudio(None, self.model)
        for _ in range(100):
            a._emit({"kind": "partial"})
        self.assertEqual([e["kind"] for e in a.poll()], ["error"])
        self.assertTrue(a._stop.is_set())
        a.close()

    def test_empty_endpoint_releases_energy_wait(self):
        s = SpeechContext()
        for t in [1000, 1010, 1020]:
            self.d.feed(t, 0, self.pcm, False)
        s.update(self.events)
        self.assertFalse(s.ready)
        self.model.ready, self.model.endpoint = True, True
        self.d.feed(1030, 0, bytes(320), False)
        s.update(self.events[1:])
        self.assertTrue(s.ready)
        self.assertEqual(s.text, [])
        self.assertIsNone(s.onset_ms)

    def test_scope_change_fails_closed(self):
        a = ArenaAudio(None, self.model)
        a._emit({"kind": "partial"})
        a._scope_changed()
        self.assertEqual([e["kind"] for e in a.poll()], ["error"])
        self.assertTrue(a._stop.is_set())


class TestContext(unittest.TestCase):
    @staticmethod
    def event(uid, version, kind, text=""):
        return dict(
            utterance_id=uid, revision=version, kind=kind, text=text, t0_ms=uid * 100, end_ms=uid * 100 + version
        )

    def test_revised_partial_replaced_and_final_sealed(self):
        s = SpeechContext()
        s.update([self.event(1, 1, "onset"), self.event(1, 2, "partial", "a")])
        self.assertEqual((s.text, s.ready, s.onset_ms), (["a"], False, 100))
        version = s.revision
        s.update([self.event(1, 3, "partial", "a"), self.event(1, 2, "partial", "old")])
        self.assertEqual(s.revision, version)
        s.update([self.event(1, 4, "partial", "b"), self.event(1, 5, "final", "b")])
        self.assertGreater(s.revision, version)
        s.update([self.event(1, 6, "partial", "late")])
        self.assertEqual((s.text, s.ready), (["b"], True))

    def test_latest_final_preserves_an_empty_endpoint_without_altering_history(self):
        s = SpeechContext()
        self.assertIsNone(s.latest_final)
        s.update([self.event(1, 1, "final", "earlier"), self.event(2, 1, "final", "  ")])
        self.assertEqual((s.latest_final.id, s.latest_final.text, s.latest_final.end_ms), (2, "", 201))
        self.assertEqual((s.ready, s.text, s.onset_ms), (True, ["earlier"], 100))
        s.update([self.event(2, 2, "final", "late")])
        self.assertFalse(s.latest_final.text)
        s.update([self.event(3, 1, "onset")])
        self.assertIsNone(s.latest_final)
        s.update([self.event(3, 2, "final", "present")])
        self.assertEqual(s.latest_final, s.sentences[-1])
        s.update([{"kind": "gap"}])
        self.assertIsNone(s.latest_final)

    def test_bounded_history_gap_and_terminal_error(self):
        s = SpeechContext()
        s.update([self.event(i, 1, "final", str(i)) for i in range(1, 6)])
        self.assertEqual(s.text, ["3", "4", "5"])
        self.assertEqual([u.onset_ms for u in s.sentences], [300, 400, 500])
        s.update([self.event(6, 1, "onset"), {"kind": "gap"}, self.event(6, 2, "final", "late")])
        self.assertEqual((s.text, s.ready, s.onset_ms), ([], True, None))
        s.update([self.event(7, 1, "final", "valid")])
        self.assertEqual(s.text, ["valid"])
        s.update([{"kind": "error"}, self.event(8, 1, "final", "ignored")])
        self.assertEqual((s.text, s.ready), ([], False))

    def test_anchor_skips_future_and_rejects_stale_or_restarted_images(self):
        a = dict(stream="x", epoch=1, ms=100, expires_ms=170, phase="quiet", reset=None)
        b = dict(a, ms=150, expires_ms=220)
        self.assertIs(state_at_onset([a, b], 140), a)
        self.assertIsNone(state_at_onset([a, b], None))
        self.assertIsNone(state_at_onset([a, b], 230))
        self.assertIsNone(state_at_onset([a, b], 140, max_lag_ms=30))
        self.assertIsNone(state_at_onset([a, dict(b, epoch=2)], 140))
        self.assertIsNone(state_at_onset([a, dict(b, reset="resize")], 140))


def _speech(text, culture):
    """Only the two fixed test sentences. Windows offline TTS writes to RAM."""
    script = """
Add-Type -AssemblyName System.Speech
$s=[System.Speech.Synthesis.SpeechSynthesizer]::new()
$s.SelectVoiceByHints([System.Speech.Synthesis.VoiceGender]::Female,
    [System.Speech.Synthesis.VoiceAge]::Adult, 0, [System.Globalization.CultureInfo]::GetCultureInfo('%s'))
$m=[System.IO.MemoryStream]::new()
$f=[System.Speech.AudioFormat.SpeechAudioFormatInfo]::new(16000,
    [System.Speech.AudioFormat.AudioBitsPerSample]::Sixteen,[System.Speech.AudioFormat.AudioChannel]::Mono)
$s.SetOutputToAudioStream($m,$f)
$s.Speak('%s')
$s.Dispose()
[Convert]::ToBase64String($m.ToArray())
""" % (culture, text)
    encoded = base64.b64encode(script.encode("utf-16le")).decode()
    reply = subprocess.run(
        ["powershell.exe", "-NoProfile", "-NonInteractive", "-EncodedCommand", encoded],
        capture_output=True,
        check=True,
        timeout=20,
        creationflags=subprocess.CREATE_NO_WINDOW,
    )
    return base64.b64decode(reply.stdout)


def smoke():
    from playwright.sync_api import sync_playwright

    raw = (
        bytes(16000)
        + _speech("Please select the first picture.", "en-US")
        + bytes(60000)
        + _speech("请选择第一张照片。", "zh-CN")
        + bytes(80000)
    )
    buf = io.BytesIO()
    with wave.open(buf, "wb") as data:
        data.setnchannels(1)
        data.setsampwidth(2)
        data.setframerate(RATE)
        data.writeframes((np.frombuffer(raw, np.int16) * 0.17).astype(np.int16).tobytes())
    uri = (
        "data:text/html,<audio autoplay src='data:audio/wav;base64," + base64.b64encode(buf.getvalue()).decode() + "'>"
    )
    model = load_recognizer()
    events = []
    with sync_playwright() as pw:
        browser = pw.chromium.launch(
            executable_path=os.environ.get("ARENA_CHROME"),
            headless=True,
            ignore_default_args=["--mute-audio"],
            args=["--autoplay-policy=no-user-gesture-required", "--disable-background-networking"],
        )
        try:
            context = browser.new_context(offline=True)
            page = context.new_page()
            with ArenaAudio(browser, model) as audio:
                page.goto(uri)
                deadline = _now() + 1000 * len(raw) / (2 * RATE) + 3000
                while _now() < deadline and sum(e["kind"] == "final" and bool(e["text"]) for e in events) < 2:
                    page.wait_for_timeout(50)
                    events.extend(audio.poll())
                    if any(e["kind"] == "error" for e in events):
                        break
        finally:
            browser.close()
    print(json.dumps(dict(packets=audio.packets, active=audio.active_packets, events=events)))
    finals = [e for e in events if e["kind"] == "final" and e["text"]]
    assert not any(e["kind"] == "error" for e in events)
    assert len(finals) == 2 and "select the first picture" in finals[0]["text"].lower()
    assert "第一张照片" in finals[1]["text"].replace(" ", "")
    assert all(e["t0_ms"] and e["t0_ms"] < e["end_ms"] <= e["published_ms"] for e in finals)


if __name__ == "__main__":
    if sys.argv[1:] == ["--smoke"]:
        smoke()
    else:
        unittest.main()
