"""Isolated local Arena driver. Logs all attempts, without exposing evaluation data to the controller."""

import argparse
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager, nullcontext
from datetime import datetime
import hashlib
import importlib
import json
from pathlib import Path
import sys
from time import perf_counter
import uuid
import zipfile

import cv2 as cv
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "packaging/ppocr")]
from agent import Controller, key_name, now  # noqa: E402
from action_trace import Transport  # noqa: E402
from arena_host import ArenaHost, TASKS  # noqa: E402


def frame_digest(image, lossless):
    return {"bgr_sha256": hashlib.sha256(image).hexdigest()} if lossless else {}


@contextmanager
def snapshots(folder, quality, *, lossless=False):
    """Overlap one redacted snapshot with capture. Never queue or drop evidence."""
    suffix, options = (".png", [cv.IMWRITE_PNG_COMPRESSION, 1]) if lossless else (
        ".jpg", [cv.IMWRITE_JPEG_QUALITY, quality]
    )

    def write(seq, image):
        ok, data = cv.imencode(suffix, image, options)
        if not ok:
            raise RuntimeError("snapshot encoding failed")
        (folder / f"capture-{seq:05d}{suffix}").write_bytes(data.tobytes())

    with ThreadPoolExecutor(max_workers=1, thread_name_prefix="snapshot") as worker:
        pending = None

        def finish():
            nonlocal pending
            job, pending = pending, None
            if job is not None:
                job.result()

        def save(seq, image):
            nonlocal pending
            finish()
            pending = worker.submit(write, seq, image.copy())

        try:
            yield save
        finally:
            finish()


class TimedPointer:
    """Record completed host calls and attempted calls that raised, without repeating input."""

    def __init__(self, host, spans):
        self.host, self.spans = host, spans

    def _call(self, kind, *args):
        start = now()
        ok = False
        try:
            result = getattr(self.host, kind)(*args)
            ok = True
            return result
        finally:
            self.spans.append(((kind, *args), start, now(), ok))

    def move(self, x, y):
        return self._call("move", x, y)

    def down(self):
        return self._call("down")

    def up(self):
        return self._call("up")


class DispatchGuard:
    """One task, one ordered speech stream. A late packet vetoes, never authorizes."""

    def __init__(self, audio, *, enabled, visible_copy=False):
        self.audio = audio
        self.enabled = enabled
        self.visible_copy = enabled and visible_copy
        self.pending = []

    def events(self, log, *, final=False):
        # Keep the normal tick as the only consumer of speech revisions. If no
        # next capture arrives, still journal any already drained events once.
        events, self.pending = self.pending, []
        if not final and self.audio and not any(e["kind"] == "error" for e in events):
            events.extend(self.audio.poll())
        if events:
            log(event="speech", events=events)
            if any(e["kind"] == "error" for e in events):
                raise RuntimeError("process audio failure")
        return events

    def check(self, controller, command):
        source = command.get("source")
        release = command["op"] == "release"
        guarded = self.enabled and not release and source in ("edit", "field", "completed_form", "allocation")
        if source == "cue" and not release:
            # Any live shortcut must remain interruptible until dispatch.
            if self.audio is None and command.get("cue_recovery") is True:
                raise ValueError("no_live_audio")
            guarded = self.audio is not None
        if self.visible_copy and source == "field" and command["op"] == "type":
            # Transport already validated the unique grant. The final audio
            # and expiry checks below must also cover time spent submitting.
            controller.reserve_visible(command)
        if guarded and self.audio:
            self.pending.extend(self.audio.poll())
            if self.pending:
                raise ValueError("speech_changed")
        stamp = now()
        if not release and stamp > controller.latest["expires_ms"]:
            raise ValueError("expired")
        if guarded and source == "allocation":
            # Placement.offer checks these against capture time. The observed
            # frame and original selection both use the same perf_counter clock.
            session = controller.slots.session
            if not 0 <= stamp - session.frame.ms <= 1250:
                raise ValueError("slot_expired")
            if session._outline is not None:
                observed, _, _, sent = session._outline
                if not (0 <= stamp - observed <= 1250 and 0 <= stamp - sent <= 3500):
                    raise ValueError("slot_expired")
        return stamp


def dispatch(host, command, *, spans=None):
    op = command["op"]
    if spans is not None and op in ("move", "drag", "release", "follow"):
        host = TimedPointer(host, spans)
    points = command.get("points", [])
    if op == "release":
        host.up()
    elif op == "press":
        host.press(key_name(command["value"]))
    elif op in ("type", "click"):
        if "commit" in command:
            from field_transfer import safe_number

            if (
                op != "type"
                or command.get("source") != "field"
                or command["commit"] != "Enter"
                or not safe_number(command.get("value"))
            ):
                raise ValueError("invalid numeric field")
        host.click(*points[0])
        if op == "type":
            host.type_text(command["value"])
            if command.get("commit") == "Enter":
                host.press("Enter")
    elif op in ("move", "follow"):
        host.move(*points[0])
        if op == "follow":
            host.down()
    elif op == "drag":
        host.move(*points[0])
        host.down()
        try:
            for (x, y), (u, v) in zip(points, points[1:]):
                # Preserve every proposed control point. Extra interpolated
                # events can each cost a display refresh and invalidate the
                # next observation while the surface itself is moving.
                steps = max(1, int(np.ceil(np.hypot(u - x, v - y) / 96)))
                if len(points) == 2 and command.get("source") in ("comparison", "edit"):
                    # Placement requires a drag start and a destination.
                    # Keep freehand paths and every explicit vertex intact.
                    steps = min(2, steps)
                for i in range(1, steps + 1):
                    host.move(round(x + (u - x) * i / steps), round(y + (v - y) * i / steps))
        finally:
            host.up()
    else:
        raise ValueError("unsupported operation")


def check_planner():
    """A cold single-slot server may answer health before it can complete a request."""
    from local_planner import Request, _complete, loads

    schema = {
        "type": "object",
        "properties": {"answer": {"type": "string", "enum": ["ok"]}},
        "required": ["answer"],
        "additionalProperties": False,
    }
    reply = _complete(Request("executor", {"input": "ok"}, schema, "Return answer ok."), 80)
    if loads(reply) != {"answer": "ok"}:
        raise ValueError("Local planner readiness check failed")


def run(args, task, folder, models):
    from arena_audio import ArenaAudio
    from speech_context import SpeechContext
    from local_planner import LocalPlanner

    folder.mkdir()
    summary = dict(run_id=args.run_id, task=task, status="setup", score=None, frames=0, dispatched=0, discontinuities=0)
    times = []
    from motion_review import Review

    transport = Transport()
    movement = Review()
    start = now()
    with (folder / "trace.jsonl").open("x", encoding="utf8") as trace:

        def log(**data):
            print(
                json.dumps(dict(t=round(now() - start, 2), **data), ensure_ascii=False, allow_nan=False),
                file=trace,
                flush=True,
            )
            if data["event"] in ("perimeter", "proposed", "sent", "denied", "safety_release"):
                movement.record(data, now)

        try:
            if getattr(args, "check_planner", False):
                probe_start = now()
                check_planner()
                summary["planner_ready_ms"] = round(now() - probe_start, 2)
            with ArenaHost(chrome=args.chrome, audio=not args.silent, render=args.render) as host:
                instruction = host.prepare(task)
                log(
                    event="selection",
                    run_id=args.run_id,
                    manifest_sha256=args.manifest_sha256,
                    task=task,
                    verified=True,
                    lang="en",
                    role="agent",
                    mode="ladder",
                    prompt_sha256=hashlib.sha256(instruction.encode("utf8")).hexdigest(),
                )
                log(event="instructions", prompt=instruction)
                controller = Controller(
                    instruction,
                    LocalPlanner(),
                    models["decider"],
                    SpeechContext(),
                    ocr=models["ocr"],
                    captioner=models["captioner"],
                    log=log,
                    speculate=args.prepare_decisions,
                )
                controller.recover_observations = getattr(args, "recover_observations", False)
                controller.cue_recovery_enabled = controller.recover_observations and not args.silent
                controller.prepare()
                context = (
                    nullcontext(None)
                    if args.silent
                    else ArenaAudio(
                        host.browser,
                        recognizer=models["speech"],
                        browser_executable=host.chrome,
                        acoustic_observer=controller.sounds.stream if controller.sounds else None,
                    )
                )
                try:
                    with context as audio, snapshots(folder, host.quality, lossless=getattr(args, "lossless", False)) as save:
                        host.start()
                        gate = DispatchGuard(audio, enabled=args.prepare_decisions,
                                             visible_copy=getattr(args, "prepare_visible_copy", False))
                        begin = now()
                        capture_until = -1
                        previous_ms = None
                        previous_cycle = None
                        summary["status"] = "deadline"
                        log(event="start")
                        try:
                            while now() - begin < args.seconds * 1000:
                                t0 = now()
                                image = host.grab_image()
                                if image is None or getattr(host, "finished", False):
                                    summary["status"] = "ended"
                                    break
                                t1 = now()
                                events = gate.events(log)
                                command = controller.tick(image, (t1 + t0) / 2, events)
                                t2 = now()
                                state = controller.latest
                                summary["frames"] += 1
                                summary["discontinuities"] += int(state["reset"] not in (None, "initial"))
                                if command is not None:
                                    if command["op"] in ("follow", "press"):
                                        capture_until = state["seq"] + 3
                                    proof = transport.propose(controller, command)
                                    log(event="proposed", seq=state["seq"], command=command, **proof)
                                    receipt = dict(
                                        proposal_id=proof["proposal_id"],
                                        decision_id=proof["decision_id"],
                                        command_sha256=proof["command_sha256"],
                                        seq=state["seq"],
                                        op=command["op"],
                                    )
                                    calls = []
                                    try:
                                        if host.intermission and command["op"] != "release":
                                            raise ValueError("intermission")
                                        dispatched = gate.check(controller, command)
                                        dispatch(host, command, spans=calls)
                                    except ValueError as exc:
                                        held = transport.held
                                        transport.receipt(controller, command["op"], False)
                                        controller.receipt(command, sent=False)
                                        log(event="denied", reason=str(exc), pointer_calls=calls, **receipt)
                                        if held:
                                            if not host.release_held():
                                                raise RuntimeError("missing follow release") from exc
                                            log(
                                                event="safety_release", decision_id=held["decision_id"], reason="denied"
                                            )
                                            controller.follow = None
                                    else:
                                        transport.receipt(controller, command["op"], True)
                                        controller.receipt(command, sent=True)
                                        log(
                                            event="sent",
                                            dispatch_ms=dispatched,
                                            ms=round(now() - t2, 2),
                                            pointer_calls=calls,
                                            **receipt,
                                        )
                                        summary["dispatched"] += 1
                                times.append([t1 - t0, t2 - t1, now() - t0])
                                interval = None if previous_ms is None else round(state["ms"] - previous_ms, 2)
                                cycle = dict(
                                    capture_ms=round(t1 - t0, 2),
                                    tick_ms=round(t2 - t1, 2),
                                    dispatch_and_log_ms=round(times[-1][2] - (t2 - t0), 2),
                                    comparison=controller.compare_sample,
                                )
                                if state["reset"] or controller.compare_sample is not None:
                                    log(
                                        event="timing",
                                        seq=state["seq"],
                                        epoch=state["epoch"],
                                        reset=state["reset"],
                                        interval_ms=interval,
                                        previous=previous_cycle if state["reset"] else None,
                                        **cycle,
                                    )
                                previous_ms, previous_cycle = state["ms"], cycle
                                if state["seq"] % args.interval == 0:
                                    log(
                                        event="frame",
                                        seq=state["seq"],
                                        ms=state["ms"],
                                        phase=state["phase"],
                                        epoch=state["epoch"],
                                        n=len(state["objects"]),
                                        audio_packets=audio.packets if audio else None,
                                        active_packets=audio.active_packets if audio else None,
                                        **frame_digest(image, getattr(args, "lossless", False)),
                                    )
                                if args.snapshots and (
                                    state["seq"] % args.interval == 0 or state["seq"] <= capture_until
                                ):
                                    save(state["seq"], image)
                            summary["elapsed_s"] = round((now() - begin) / 1000, 3)
                        finally:
                            if transport.held or controller.follow:
                                if not host.release_held() or transport.held is None:
                                    raise RuntimeError("missing follow release")
                                log(event="safety_release", decision_id=transport.held["decision_id"], reason="end")
                                controller.follow = None
                                transport.held = None
                            gate.events(log, final=True)
                        if audio:
                            summary.update(audio_packets=audio.packets, active_packets=audio.active_packets)
                    if controller.sounds:
                        summary["acoustic_counts"] = controller.sounds.stream.counts()
                    if getattr(host, "finished", False):
                        result = host.save_result(folder)
                        summary.update(
                            result_sha256=hashlib.sha256((folder / "result.json").read_bytes()).hexdigest(),
                            screen_sha256=hashlib.sha256((folder / "result.png").read_bytes()).hexdigest(),
                            valid=result["valid"],
                        )
                        # The ten-round export omits language. Both Start and
                        # RUN COMPLETE were verified in English by the host.
                        if not (
                            result.get("complete") is True
                            and result.get("role") == "agent"
                            and result.get("mode") == "ladder"
                            and result.get("valid") == (10 if task == "A1" else 5)
                            and result.get("lang", "en" if task == "A1" else None) == "en"
                        ):
                            raise ValueError("mismatched Arena report")
                        summary["score"] = result["average"]
                finally:
                    controller.close()
        except Exception as exc:
            summary.update(status="error", error=type(exc).__name__)
            import traceback

            traceback.print_exc()
        finally:
            if times:
                summary["capture_processing_loop_ms_p50_p95"] = np.percentile(times, [50, 95], axis=0).round(2).tolist()
            review = movement.finish()
            if review["opportunities"] or review.get("observer_fault"):
                log(event="trajectory_forecast", **review)
            log(event="end", summary=summary)
            (folder / "attempt.json").write_text(json.dumps(summary, indent=2), encoding="utf8")
    print(json.dumps(summary), flush=True)
    return summary


def main():
    from freefall.decide import get_decider, sonic
    from arena_audio import load_recognizer
    from ocr import ROOT as OCR_ROOT
    from ocr import ScreenOCR
    from provenance import capture

    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--tasks", nargs="+", choices=TASKS, default=TASKS)
    parser.add_argument("--chrome", type=Path)
    parser.add_argument("--render", choices=("default", "d3d11"), default="default")
    parser.add_argument("--seconds", type=int, default=600)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--silent", action="store_true", help="Diagnostic only")
    parser.add_argument("--snapshots", action="store_true")
    parser.add_argument("--lossless", action="store_true", help="Diagnostic PNG copies of redacted observations")
    parser.add_argument("--prepare-decisions", action="store_true", help="Prepare likely Pro inputs in task memory")
    parser.add_argument("--recover-observations", action="store_true",
                        help="Require fresh observations before resuming interrupted work")
    parser.add_argument("--check-planner", action="store_true", help="Verify a fixed local reply before opening each task")
    parser.add_argument("--planner-process", choices=("resident", "private-default", "private-no-cache"),
                        default="resident", help="Optional benchmark-owned local planner on a private loopback port")
    parser.add_argument("--prepare-visible-copy", action="store_true",
                        help="Start encoding an independent same-column value before dispatch")
    parser.add_argument("--interval", type=int, default=60)
    parser.add_argument("--florence", type=Path)
    args = parser.parse_args()
    if args.lossless and not args.snapshots:
        parser.error("--lossless requires --snapshots")
    if args.prepare_visible_copy and not args.prepare_decisions:
        parser.error("--prepare-visible-copy requires --prepare-decisions")
    if len(set(args.tasks)) != len(args.tasks) or args.seconds <= 0 or args.interval < 1:
        parser.error("unique tasks and positive deadline required")
    args.output.mkdir(parents=True, exist_ok=False)
    cv.setNumThreads(1)
    files = [
        *Path(__file__).parent.glob("*.py"),
        Path(__file__).with_name("arena_prompts.json"),
        *(ROOT / "src/freefall/perception").glob("*.py"),
        *(ROOT / "src/freefall/perception/fields").glob("*.py"),
        ROOT / "src/freefall/__init__.py",
        ROOT / "src/freefall/config.py",
        ROOT / "src/freefall/types.py",
        ROOT / "src/freefall/redact.py",
        ROOT / "src/freefall/private_dir.py",
        ROOT / "src/freefall/providers/__init__.py",
        ROOT / "src/freefall/providers/base.py",
        ROOT / "src/freefall/decide/__init__.py",
        ROOT / "src/freefall/decide/base.py",
        ROOT / "src/freefall/decide/sonic.py",
    ]
    # Preload all lazy policy dependencies once, before a task has been selected.
    # Keep an inspectable copy of the exact source without model assets or user data.
    modules = (
        "selection",
        "continuous_target",
        "visual_bindings",
        "interaction",
        "bindings",
        "temporal_query",
        "local_planner",
        "speech_context",
        "adaptive.broker",
        "local_llama",
        "freefall.perception.records",
        "freefall.perception.event_examples",
        "freefall.perception.surfaces",
        "freefall.perception.aligned_values",
        "spoken_fields",
        "freefall.perception.local_motion",
        "freefall.perception.reticles",
        "freefall.perception.viewports",
        "freefall.perception.confirm_mark",
    )
    for name in modules:
        importlib.import_module(name)
    import local_llama
    from stage import verify, DEFAULT_ROOT

    arena = verify(DEFAULT_ROOT)
    if not arena["ok"]:
        raise RuntimeError("Arena asset verification failed")
    files.extend(
        [
            ROOT / "scripts/adaptive/__init__.py",
            ROOT / "scripts/adaptive/broker.py",
            ROOT / "scripts/adaptive/strict_json.py",
            ROOT / "scripts/local_llama.py",
            ROOT / "packaging/ppocr/ocr.py",
        ]
    )
    hashes = {}
    with zipfile.ZipFile(args.output / "sources.zip", "x", compression=zipfile.ZIP_DEFLATED) as archive:
        for p in files:
            if p.name.startswith("test_"):
                continue
            name = p.resolve().relative_to(ROOT).as_posix()
            data = p.read_bytes()
            hashes[name] = hashlib.sha256(data).hexdigest()
            archive.writestr(name, data)
    args.run_id = uuid.uuid4().hex
    manifest = dict(
        run_id=args.run_id,
        date=datetime.now().astimezone().isoformat(),
        tasks=args.tasks,
        limit_s=args.seconds,
        speech=not args.silent,
        render_requested=args.render,
        snapshot_interval=args.interval if args.snapshots else None,
        florence=bool(args.florence),
        action_trace_version=5,
        prepare_decisions=args.prepare_decisions,
        recover_observations=args.recover_observations,
        check_planner=args.check_planner,
        prepare_visible_copy=args.prepare_visible_copy,
        arena=arena,
        archive_sha256=hashlib.sha256((args.output / "sources.zip").read_bytes()).hexdigest(),
        source_hashes=hashes,
    )
    if args.lossless:
        manifest["snapshot_format"] = "png"
    if args.planner_process != "resident":
        manifest["planner_process"] = args.planner_process
    start = perf_counter()
    try:
        models = dict(
            decider=get_decider("sonic:pro"),
            ocr=ScreenOCR("cpu", threads=2, limit=800),
            speech=None if args.silent else load_recognizer(),
            captioner=None,
        )
        florence_files = None
        if args.florence:
            from florence import FILES, RegionCaptioner

            models["captioner"] = RegionCaptioner(args.florence, 2)
            florence_files = FILES
        print("loaded", round(perf_counter() - start, 2), flush=True)
        manifest["provenance"] = capture(
            ROOT,
            llama=local_llama,
            ocr_root=OCR_ROOT,
            sonic=sonic,
            decider=models["decider"],
            speech=models["speech"] is not None,
            florence_files=florence_files,
            custom_browser=args.chrome is not None,
        )
    finally:
        # Preserve a failed startup attempt without claiming successful model verification.
        manifest.setdefault("provenance", dict(schema=1, status="initialization_incomplete"))
        (args.output / "manifest.json").write_text(json.dumps(manifest, indent=2), encoding="utf8")
    args.manifest_sha256 = hashlib.sha256((args.output / "manifest.json").read_bytes()).hexdigest()
    from isolated_qwen import private_planner

    with nullcontext() if args.planner_process == "resident" else private_planner(args.planner_process):
        for task in args.tasks:
            catalog = "benchmarks/semantic_perception/arena_prompts.json"
            if hashlib.sha256((ROOT / catalog).read_bytes()).hexdigest() != hashes[catalog]:
                raise RuntimeError("prompt catalogue changed during run")
            with models["decider"].embedding_session():
                run(args, task, args.output / task, models)


if __name__ == "__main__":
    main()
