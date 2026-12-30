"""Windows process-tree loopback for one dedicated, locally launched Chromium page.

No microphone, device-loopback fallback, page scripts, file audio, or cloud ASR.
All event times use perf_counter milliseconds. Use only with an owned browser.
"""

from __future__ import annotations

import ctypes as ct
from pathlib import Path
import os
from queue import Empty, Full, Queue
import struct
import sys
from threading import Event, Thread
from time import perf_counter
from uuid import UUID

import numpy as np

RATE = 16000
P, U, Q, HR = ct.c_void_p, ct.c_uint32, ct.c_uint64, ct.c_int32
_PENDING = {}


def _now():
    return perf_counter() * 1000


def _guid(text):
    return UUID(text).bytes_le


def _call(obj, index, result, *argtypes):
    table = ct.cast(obj, ct.POINTER(ct.POINTER(P))).contents
    return ct.WINFUNCTYPE(result, P, *argtypes)(table[index])


def _check(status, operation):
    if status < 0:
        raise OSError(f"{operation}: HRESULT 0x{status & 0xFFFFFFFF:08x}")


def _release(obj):
    if obj:
        _call(obj, 2, U)(obj)


def _parent(pid):
    """Check just the nominated process. Never enumerate or open audio sessions."""
    kernel = ct.WinDLL("kernel32", use_last_error=True)
    kernel.OpenProcess.restype = P
    process = kernel.OpenProcess(0x1000, False, U(pid))
    if not process:
        raise ct.WinError(ct.get_last_error())
    try:
        # PROCESS_BASIC_INFORMATION consists of six pointer-sized slots.
        fields = (P * 6)()
        query = ct.WinDLL("ntdll").NtQueryInformationProcess
        _check(query(P(process), 0, fields, ct.sizeof(fields), None), "query parent")
        return fields[5]
    finally:
        kernel.CloseHandle(P(process))


def _launched_browser(process, driver_path, executable):
    """Accept only a unique Chromium child of the local Playwright driver."""
    drivers = [p for p in process.children() if Path(p.exe()).resolve() == driver_path]
    if len(drivers) != 1:
        raise ValueError("no unique local Playwright driver")
    children = [
        p
        for p in drivers[0].children()
        if Path(p.exe()).name.lower()
        in {"chrome-headless-shell.exe", "chrome.exe", "headless_shell.exe", "chromium.exe"}
    ]
    if len(children) != 1 or (executable and Path(children[0].exe()).resolve() != Path(executable).resolve()):
        raise ValueError("no unique local Chromium process")
    return children[0].pid


def _owned_pid(browser, executable=None):
    if sys.platform != "win32" or sys.getwindowsversion().build < 20348:
        raise OSError("Windows process loopback unavailable")
    if len(browser.contexts) != 1 or len(browser.contexts[0].pages) != 1:
        raise ValueError("requires one dedicated browser context and one page")
    import psutil
    import playwright

    driver_path = (Path(playwright.__file__).resolve().parent / "driver" / "node.exe").resolve(strict=True)
    pid = _launched_browser(psutil.Process(), driver_path, executable)
    if type(pid) is not int or not 0 < pid < 2**32 or _parent(_parent(pid)) != os.getpid():
        raise ValueError("browser is not a child of this process's Playwright driver")
    return pid


def _activate(pid):
    """Activate IAudioClient for the nominated process tree only."""
    done = Event()
    # CLSID-free in-process COM handler. Keep callbacks pinned until final Release.
    supported = {
        _guid("00000000-0000-0000-c000-000000000046"),  # IUnknown
        _guid("94ea2b94-e9cc-49e0-c0ff-ee64ca8f5b90"),  # IAgileObject
        _guid("41d949ab-9862-444a-80f6-c261334da5eb"),  # IActivateAudioInterfaceCompletionHandler
    }
    refs = 1

    @ct.WINFUNCTYPE(U, P)
    def add_ref(this):
        nonlocal refs
        refs += 1
        return refs

    @ct.WINFUNCTYPE(U, P)
    def release(this):
        nonlocal refs
        refs -= 1
        if not refs:
            _PENDING.pop(this, None)
        return refs

    @ct.WINFUNCTYPE(HR, P, P, ct.POINTER(P))
    def query(this, interface, out):
        if ct.string_at(interface, 16) in supported:
            out[0] = this
            add_ref(this)
            return 0
        out[0] = None
        return -2147467262  # E_NOINTERFACE

    @ct.WINFUNCTYPE(HR, P, P)
    def completed(this, operation):
        done.set()
        return 0

    class Variant(ct.Structure):
        _fields_ = [("type", ct.c_uint16), ("reserved", ct.c_uint16 * 3), ("length", U), ("data", P)]

    params = (U * 3)(1, pid, 0)  # PROCESS_LOOPBACK, INCLUDE_TARGET_PROCESS_TREE
    args = Variant(65, (ct.c_uint16 * 3)(), ct.sizeof(params), ct.addressof(params))  # VT_BLOB
    callbacks = (query, add_ref, release, completed)
    table = (P * 4)(*(ct.cast(f, P) for f in callbacks))
    handler = P(ct.addressof(table))
    key = ct.addressof(handler)
    activate = ct.WinDLL("Mmdevapi").ActivateAudioInterfaceAsync
    activate.argtypes = [ct.c_wchar_p, P, P, P, P]
    operation, client, status = P(), P(), HR()
    _PENDING[key] = (handler, callbacks, table, params, args)
    try:
        iid = _guid("1cb9ad4c-dbfa-4c32-b178-c2f568a703b2")
        _check(
            activate(r"VAD\Process_Loopback", iid, ct.byref(args), ct.byref(handler), ct.byref(operation)), "activate"
        )
        if not done.wait(5):
            raise TimeoutError("process loopback activation")
        _check(_call(operation, 3, HR, P, P)(operation, ct.byref(status), ct.byref(client)), "GetActivateResult")
        _check(status.value, "activate process")
        return client
    finally:
        _release(operation)
        release(key)


def _capture(pid, stop, ready, send):
    """Read PCM16 directly with WASAPI, always releasing a packet before delivery."""
    ole = ct.WinDLL("ole32")
    _check(ole.CoInitializeEx(None, 0), "initialize MTA")
    client, capture = P(), P()
    started = False
    try:
        client = _activate(pid)
        fmt = struct.pack("<HHIIHHH", 1, 1, RATE, RATE * 2, 2, 16, 0)
        init = _call(client, 3, HR, U, U, Q, Q, P, P)
        _check(init(client, 0, 0x80020000, 1_000_000, 0, fmt, None), "initialize process loopback")
        iid = _guid("c8adbd64-e71e-48a0-a4de-185c395cd317")
        _check(_call(client, 14, HR, P, P)(client, iid, ct.byref(capture)), "capture service")
        get = _call(capture, 3, HR, P, P, P, P, P)
        release = _call(capture, 4, HR, U)
        available = _call(capture, 5, HR, P)
        data, count, flags, pos, qpc = P(), U(), U(), Q(), Q()
        _check(_call(client, 10, HR)(client), "start capture")
        started = True
        ready.set()
        while not stop.is_set():
            _check(available(capture, ct.byref(count)), "next capture packet")
            if not count.value:
                stop.wait(0.005)
                continue
            count.value = 0
            code = get(capture, ct.byref(data), ct.byref(count), ct.byref(flags), ct.byref(pos), ct.byref(qpc))
            _check(code, "capture buffer")
            if code == 0x08890001 or not count.value:  # AUDCLNT_S_BUFFER_EMPTY
                stop.wait(0.006)
                continue
            try:
                size = count.value * 2
                if not data.value and not flags.value & 2:
                    raise OSError("missing WASAPI sample data")
                pcm = bytes(size) if flags.value & 2 else ct.string_at(data, size)
            finally:
                _check(release(capture, count.value), "release capture buffer")
            send(qpc.value / 10000, pos.value, flags.value, pcm)
    finally:
        if started:
            _call(client, 11, HR)(client)
        _release(capture)
        _release(client)
        ole.CoUninitialize()


def load_recognizer():
    """Load before starting the task. This uses the project's local bilingual CPU model."""
    import sherpa_onnx

    root = Path(__file__).resolve().parents[2] / ".tools" / "speech"
    return sherpa_onnx.OnlineRecognizer.from_transducer(
        tokens=str(root / "tokens.txt"),
        encoder=str(root / "encoder.int8.onnx"),
        decoder=str(root / "decoder.onnx"),
        joiner=str(root / "joiner.int8.onnx"),
        num_threads=2,
        enable_endpoint_detection=True,
        rule1_min_trailing_silence=3.0,
        rule2_min_trailing_silence=0.65,
        rule3_min_utterance_length=25.0,
    )


class _Decoder:
    """Causal timestamps. An onset marks energy, not an authenticated voice or instruction."""

    def __init__(self, model, emit):
        self.model, self.emit = model, emit
        self.stream = model.create_stream()
        self.last_end = None
        self.prior_packet = None
        self.utterance = 0
        self._clear()

    def _clear(self):
        self.onset = self.candidate = None
        self.quiet_at = self.quiet_since = None
        self.clock_error = 0.0
        self.zero_samples = 0
        self.active = False
        self.previous = ""
        self.revision = 0

    def _notify(self, kind, end, text="", reason="", **timing):
        self.revision += 1
        if kind == "final" and self.quiet_at is not None:
            timing["timing_only_quiet_ms"] = self.quiet_at
        self.emit(
            dict(
                kind=kind,
                text=text,
                utterance_id=self.utterance,
                revision=self.revision,
                t0_ms=self.onset,
                end_ms=end,
                published_ms=_now(),
                reason=reason,
                **timing,
            )
        )

    def _gap(self, reason, **timing):
        self._notify("gap", self.last_end, reason=reason, **timing)
        self._clear()
        self.stream = self.model.create_stream()
        self.last_end = None
        self.prior_packet = None

    def feed(self, t, flags, pcm, dropped, position=None):
        if not np.isfinite(t) or t <= 0 or flags & 4:  # AUDCLNT_BUFFERFLAGS_TIMESTAMP_ERROR
            self._gap("unreliable_clock")
            return
        if dropped:
            self._gap("queue_overrun")
        elif self.last_end is not None and (flags & 1 or abs(t - self.last_end) > 8):
            # A driver boundary can have apparently contiguous timestamps.
            # Report the two observations separately. Either invalidates state.
            boundary = dict(flagged=bool(flags & 1), offset_ms=round(t - self.last_end, 3))
            # Compare device counter deltas with delivered sample counts
            # offline. A resampled device clock need not be in PCM units.
            # These measurements never authorize bridging a discontinuity.
            if self.prior_packet and type(position) is int and position >= 0:
                previous, count = self.prior_packet
                boundary.update(device_step=position - previous, prior_pcm_frames=count)
            self._gap("discontinuity", boundary=boundary)
        samples = np.frombuffer(pcm, np.int16).astype(np.float32) / 32768
        end = t + 1000 * len(samples) / RATE
        # Two adjacent PCM packets may have a fractional-sample overlap in
        # their QPC timestamps. Correct only the onset at that boundary.
        # Keep the measured endpoint, larger overlaps and all gaps intact.
        start = self.last_end if self.last_end is not None and 0 < self.last_end - t < 1000 / RATE else t
        # The normal decoder accepts small driver jitter. Measuring silence
        # additionally needs contiguous packets. Opposite errors cannot cancel.
        if not self.active and self.candidate is None:
            self.clock_error = 0.0
        if self.last_end is not None:
            drift = abs(t - self.last_end)
            self.clock_error += drift if drift <= 1000 / RATE else float("inf")
        self.last_end = end
        self.prior_packet = (position, len(samples)) if type(position) is int and position >= 0 else None
        if not self.active:
            if np.mean(samples * samples) > 0.004**2:
                if self.candidate is None:
                    self.candidate = start
                if end - self.candidate >= 25:
                    self.utterance += 1
                    self.active = True
                    self.onset = self.candidate
                    self._notify("onset", end)
            else:
                self.candidate = None
        self.stream.accept_waveform(RATE, samples)
        while self.model.is_ready(self.stream):
            begin = _now()
            self.model.decode_stream(self.stream)
            text = self.model.get_result(self.stream).strip()
            cost = dict(start_age_ms=round(begin - end, 2), compute_ms=round(_now() - begin, 2))
            if text and not self.active:
                # Weak input can be recognized without crossing the energy threshold.
                # Keep the time unknown rather than using ASR publication as the onset.
                self.utterance += 1
                self.active = True
            if text != self.previous:
                self._notify("partial", end, text, decode=cost)
                self.previous = text
            if self.model.is_endpoint(self.stream):
                # Empty final cancels an energy onset that never became words.
                if self.active:
                    self._notify("final", end, text, decode=cost)
                self.model.reset(self.stream)
                self._clear()
        if (
            self.active
            and self.revision == 1
            and self.onset is not None
            and not self.previous
            and self.clock_error <= 8
            and self.quiet_at is None
        ):
            self._measure_quiet(start, end, samples)

    def _measure_quiet(self, start, end, samples):
        """Report the first qualifying timestamp only on the native endpoint.

        Never close a stream, infer absence of speech or change any revision.
        A later word in the same segment is an important counterexample.
        """
        if not len(samples) or np.any(samples):
            self.quiet_since = None
            self.zero_samples = 0
            return
        if self.quiet_since is None:
            self.quiet_since = start
        if not 0 < self.quiet_since - self.onset <= 360:
            return
        self.zero_samples += len(samples)
        duration = self.zero_samples * 1000 / RATE
        elapsed = end - self.quiet_since
        if abs(duration - elapsed) <= 8 and min(elapsed, duration) - self.clock_error >= 1400:
            self.quiet_at = end


class ArenaAudio:
    """Context manager for one local synchronous Playwright browser.

    Enter after opening its sole page and before starting the task. Exit before
    closing the browser. Use a separate recognizer per simultaneously active stream.
    """

    def __init__(self, browser, recognizer=None, acoustic_observer=None, browser_executable=None):
        self.browser = browser
        self.model = recognizer
        self.acoustic_observer = acoustic_observer
        self.browser_executable = browser_executable
        self._input, self._output = Queue(96), Queue(96)
        self._stop, self._ready = Event(), Event()
        self._threads = []
        self._dropped = False
        self._failure = None
        self._context = None
        self.packets = self.active_packets = 0

    def _emit(self, event):
        try:
            self._output.put_nowait(event)
        except Full:
            self._fail(BufferError("unconsumed speech events"))

    def _send(self, qpc, position, flags, pcm):
        self.packets += 1
        try:
            self._input.put_nowait((qpc, flags, pcm, self._dropped, position))
            self._dropped = False
        except Full:
            self._dropped = True

    def _fail(self, exc):
        self._failure = exc
        self._stop.set()
        self._ready.set()

    def _scope_changed(self, *_):
        self._fail(RuntimeError("dedicated page was closed or a second page appeared"))

    def _listen(self, pid):
        try:
            _capture(pid, self._stop, self._ready, self._send)
        except Exception as exc:
            self._fail(exc)

    def _transcribe(self):
        try:
            worker = _Decoder(self.model, self._emit)
            while not self._stop.is_set():
                try:
                    packet = self._input.get(timeout=0.05)
                except Empty:
                    continue
                self.active_packets += int(np.max(np.abs(np.frombuffer(packet[2], np.int16).astype(np.int32))) > 128)
                if self.acoustic_observer is not None:
                    self.acoustic_observer.feed(*packet[:4])
                worker.feed(*packet)
        except Exception as exc:
            self._fail(exc)

    def __enter__(self):
        if self._threads or self._stop.is_set():
            raise RuntimeError("audio context cannot be reused")
        pid = _owned_pid(self.browser, self.browser_executable)
        if self.model is None:
            self.model = load_recognizer()
        try:
            context = self.browser.contexts[0]
            self._page = context.pages[0]
            self._context = context
            self._context.on("page", self._scope_changed)
            self._page.on("close", self._scope_changed)
            for fn, args in [(self._transcribe, ()), (self._listen, (pid,))]:
                thread = Thread(target=fn, args=args, daemon=True)
                thread.start()
                self._threads.append(thread)
            if not self._ready.wait(8):
                raise TimeoutError("no WASAPI activation")
            if self._failure is not None:
                raise RuntimeError("failed to start browser audio") from self._failure
            return self
        except BaseException:
            self.close()
            raise

    def poll(self):
        """Nonblocking. A gap supersedes previous hypotheses. An error ends the stream."""
        if self._context and (len(self.browser.contexts) != 1 or self._context.pages != [self._page]):
            self._scope_changed()
        out = []
        while True:
            try:
                out.append(self._output.get_nowait())
            except Empty:
                break
        if self._failure is not None:
            return [
                dict(kind="error", reason=str(self._failure), text="", t0_ms=None, end_ms=None, published_ms=_now())
            ]
        return out

    def close(self):
        self._stop.set()
        if self._context is not None:
            self._context.remove_listener("page", self._scope_changed)
            self._page.remove_listener("close", self._scope_changed)
            self._context = None
        for thread in self._threads:
            thread.join(6)
            if thread.is_alive():
                raise TimeoutError("audio worker did not close")
        # No queued PCM retained across tasks.
        self._input = Queue(96)

    def __exit__(self, *exc):
        self.close()
