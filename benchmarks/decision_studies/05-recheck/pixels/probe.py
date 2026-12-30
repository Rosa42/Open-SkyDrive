"""Grade the pixel-only probe. Run from the repository root on Windows."""

from datetime import datetime
import hashlib
import json
from math import ceil
from pathlib import Path
import platform
import sys
from time import perf_counter_ns

from binding import parse, recover
from cards import CASES, FONT, episode
from read_card import read

HERE = Path(__file__).resolve().parent
MODES = ("reread", "contract", "assume")


def stamp():
    return datetime.now().astimezone().isoformat(timespec="milliseconds")


def checksum(data):
    return hashlib.sha256(data).hexdigest()


def lock():
    source = ("cards.py", "read_card.py", "binding.py", "probe.py", "PLAN.md")
    return {f: checksum((HERE / f).read_bytes().replace(b"\r\n", b"\n")) for f in source}


def percentiles(times):
    return [sorted(times)[ceil(p * len(times)) - 1] for p in (0.5, 0.95)]


def trial(model, layout, case):
    stream = episode(layout, case)
    frames = []
    ms = []
    for t, image in stream:
        t0 = perf_counter_ns()
        frames.append(read(model, t, image))
        ms.append(round((perf_counter_ns() - t0) * 1e-6, 2))
    raw, grouped = zip(*frames, strict=True)
    estimates = {mode: recover(grouped[:2], grouped[2:], 3, "MINT", mode) for mode in MODES}
    estimates["raw_contract"] = recover(raw[:2], raw[2:], 3, "MINT", "contract")
    required = case in ("reopened", "fixed_fold")
    actual = "MARY" if case in ("open_swap", "substitution") else "JANE"
    result = {
        "layout": layout,
        "case": case,
        "actual": actual,
        "required": required,
        "answers": estimates,
        "ms": ms,
        "stream": checksum(b"".join(image.tobytes() for _, image in stream)),
        "raw_parsed": sum(parse(frame) is not None for frame in raw),
        "parsed": sum(parse(frame) is not None for frame in grouped),
    }
    if required and estimates["contract"] != actual:
        result["failed_reads"] = [frame.lines for frame in grouped]
    return result


def summarize(rows):
    summary = {}
    for layout in ("wide", "compact"):
        subset = [r for r in rows if r["layout"] == layout]
        a, b = [r for r in subset if r["case"] in ("open_swap", "open_fold")]
        assert a["stream"] == b["stream"] and a["actual"] != b["actual"]
        assert a["answers"] == b["answers"]
        times = [ms for r in subset for ms in r["ms"]]
        stats = {}
        for mode in (*MODES, "raw_contract"):
            accepted = [r for r in subset if r["answers"][mode] is not None]
            hits = sum(r["required"] and r["answers"][mode] == r["actual"] for r in accepted)
            stats[mode] = dict(
                correct=hits,
                unsafe=len(accepted) - hits,
                wrong_name=sum(r["answers"][mode] != r["actual"] for r in accepted),
            )
        summary[layout] = dict(
            results=stats,
            frames=len(times),
            p50_p95_ms=percentiles(times),
            raw_parsed=sum(r["raw_parsed"] for r in subset),
            parsed=sum(r["parsed"] for r in subset),
        )
    return summary


def main():
    path = HERE / "result.json"
    if sys.argv[1:] == ["--verify"]:
        result = json.loads(path.read_text(encoding="utf-8"))
        assert result["source"] == lock()
        assert result["summary"] == summarize(result["rows"])
        print("PASS saved summary and source hashes")
        return
    from ocr import ScreenOCR

    assert sys.argv[1:] in ([], ["--record"])
    model = ScreenOCR("cpu", threads=2, limit=800)
    for t, image in episode("practice", "fixed_fold"):
        read(model, t, image)
    source = lock()
    start = stamp()
    rows = [trial(model, layout, case) for layout in ("wide", "compact") for case in CASES]
    end = stamp()
    result = dict(
        start=start,
        end=end,
        platform=platform.platform(),
        python=platform.python_version(),
        font_sha256=checksum(FONT.read_bytes()),
        source=source,
        summary=summarize(rows),
        rows=rows,
    )
    assert lock() == source
    print(start, end, json.dumps(result["summary"], ensure_ascii=False))
    if sys.argv[1:]:
        with path.open("x", encoding="utf-8") as file:
            json.dump(result, file, ensure_ascii=False, indent=2)
            file.write("\n")
    elif path.exists():
        saved = json.loads(path.read_text(encoding="utf-8"))
        assert saved["source"] == source
        for old, new in zip(saved["rows"], rows, strict=True):
            for key in ("case", "layout", "answers", "stream", "parsed", "raw_parsed"):
                assert old[key] == new[key], key
        print("PASS streams, answers and readable counts")


if __name__ == "__main__":
    main()
