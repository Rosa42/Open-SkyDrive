"""Offline streaming speech recognition, one microphone stream per listening session."""
from pathlib import Path
from threading import Thread, Event
from queue import Queue

ROOT = Path(__file__).resolve().parents[1] / ".tools" / "speech"


def recognizer():
    import sherpa_onnx
    def model(name):
        return str(next(ROOT.glob(f"*{name}*.onnx")))
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(ROOT / "tokens.txt"), encoder=model("encoder"),
        decoder=model("decoder"), joiner=model("joiner"),
        num_threads=2, enable_endpoint_detection=True,
        rule1_min_trailing_silence=3.0, rule2_min_trailing_silence=1.1,
        rule3_min_utterance_length=25.0)


class Voice:
    def __init__(self):
        self.events = Queue()
        self.stop = Event()
        self.engine = None
        self.thread = None

    def start(self):
        if self.thread and self.thread.is_alive():
            return False
        self.stop.clear()
        self.thread = Thread(target=self.listen, daemon=True)
        self.thread.start()
        return True

    def listen(self):
        try:
            import sounddevice as sd
            device = sd.query_devices(kind="input")
            rate = int(device["default_samplerate"])
            if not self.engine:
                self.engine = recognizer()
            rec = self.engine
            stream = rec.create_stream()
            previous = ""
            with sd.InputStream(samplerate=rate, channels=1, dtype="float32") as mic:
                self.events.put(("ready", ""))
                while not self.stop.is_set():
                    data, _ = mic.read(rate // 10)
                    stream.accept_waveform(rate, data[:, 0].copy())
                    while rec.is_ready(stream):
                        rec.decode_stream(stream)
                    text = rec.get_result(stream).strip()
                    if text != previous:
                        self.events.put(("partial", text))
                        previous = text
                    if rec.is_endpoint(stream):
                        if text:
                            self.events.put(("final", text))
                        rec.reset(stream)
                        previous = ""
        except Exception as exc:
            self.events.put(("error", str(exc)))
