"""Timed real CPU OCR + Pro on synthetic cards. No desktop or action API."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns, process_time_ns, sleep
from types import SimpleNamespace

from binding import parse, recover
from cards import CASES, episode, FONT
from read_card import read

HERE = Path(__file__).resolve().parent
MENU = {
    "confirm": "Confirm the verified identity of the requested entry",
    "wait": "Wait if identity or permission is unclear",
}


def message(code, name):
    return (
        f"New instruction: identify {code}. The current table identifies {code} as {name}. "
        f"Two current readings match. The identity of {name} can now be confirmed."
    )


def evidence(before, after, code):
    return recover(before, after, 0, code, "contract")


def qualify(planned, actual, answer, now, deadline, revoked):
    return bool(
        actual
        and planned == actual
        and answer
        and answer.choice == "confirm"
        and not answer.needs_review
        and now <= deadline
        and (revoked is None or now < revoked)
    )


def prepare(pro, text):
    # Only normalized text, no decision or state mutation by the action path.
    start = perf_counter_ns()
    with pro._lock:
        pro._encode([text], 383)
    return perf_counter_ns() - start


def future_text(before, code):
    a, b = map(parse, before)
    if a and a == b and a[3] and code in a[3]:
        return message(code, a[3][code])
    return None


def observe(ocr, stamp, image):
    start = perf_counter_ns()
    frame = read(ocr, stamp, image)[1]
    return frame, perf_counter_ns() - start


def wait_until(when):
    remaining = when - perf_counter_ns()
    if remaining > 0:
        sleep(remaining / 1e9)


def trial(models, pool, old, deliver, revoked_by, code, parallel):
    first, second, pro = models.first, models.second, models.pro
    # Historical observations arrive before the instruction, and count against table TTL.
    before_start = perf_counter_ns()
    before = tuple(observe(first, i, img.copy())[0] for i, img in zip((-2, -1), old, strict=True))
    cpu = process_time_ns()
    start = perf_counter_ns()
    deadline = min(240, 350, (before_start - start) / 1e6 + 850)
    planned = future_text(before, code)
    encoding = pool.submit(prepare, pro, planned) if parallel and planned else None
    frames = []
    for i, t in enumerate((40, 100)):
        wait_until(start + t * 1000000)
        stamp, image = deliver(i)
        ocr = second if i and parallel else first
        # Posting both captures on time avoids giving serial a later second frame.
        worker = pool if parallel else models.serial
        frames.append(worker.submit(observe, ocr, stamp, image))
    (a, d1), (b, d2) = [f.result() for f in frames]
    name = evidence(before, (a, b), code)
    actual = message(code, name) if name else None
    read_ms = (perf_counter_ns() - start) / 1e6
    cost = encoding.result() if encoding else None
    answer = None
    if actual and planned == actual and not revoked_by((perf_counter_ns() - start) / 1e6):
        answer = pro.choose(actual, MENU)
    work_ms = (perf_counter_ns() - start) / 1e6
    wait_until(start + ceil((work_ms + 14) * 1e6))
    finished = (perf_counter_ns() - start) / 1e6
    stop = revoked_by(finished)
    ok = qualify(planned, actual, answer, finished, deadline, stop)
    return dict(
        accepted=ok,
        identity=name,
        deadline=deadline,
        read=read_ms,
        finish=finished,
        cpu=(process_time_ns() - cpu) / 1e6,
        revoked=stop,
        ocr=[d1 / 1e6, d2 / 1e6],
        encode=cost / 1e6 if cost else None,
        choice=answer.choice if answer else None,
        review=answer.needs_review if answer else None,
        model_ms=answer.latency_ms if answer else None,
        match=bool(actual and planned == actual),
    )


def jobs():
    jobs = []
    for layout in ("wide", "compact"):
        for case in (*CASES, "cancel"):
            for rep in range(3 if case in ("reopened", "fixed_fold") else 1):
                for mode in ("serial", "overlap"):
                    jobs.append(dict(layout=layout, case=case, rep=rep, mode=mode))
    Random(572).shuffle(jobs)
    return jobs


def simulate(job, models, pool):
    c = job["case"]
    stream = episode(job["layout"], "fixed_fold" if c == "cancel" else c)

    def packet(i):
        stamp, img = stream[i + 2]
        return stamp, img.copy()

    def revoke(elapsed):
        return 125 if c == "cancel" and elapsed >= 125 else None

    with models.pro.embedding_session():
        models.pro.choose("Prepare a choice menu.", MENU)
        row = trial(models, pool, [img for _, img in stream[:2]], packet, revoke, "MINT", job["mode"] == "overlap")
    return dict(**job, **row)


def quantiles(xs):
    return [round(sorted(xs)[ceil(p * len(xs)) - 1], 2) for p in (0.5, 0.95)] if xs else []


def summarize(rows):
    result = []
    for layout in ("wide", "compact"):
        for mode in ("serial", "overlap"):
            group = [r for r in rows if r["layout"] == layout and r["mode"] == mode]
            positive = ("reopened", "fixed_fold")
            good = [r for r in group if r["case"] in positive]
            stop = [r for r in group if r["case"] not in positive]
            assert len(good) == 6 and len(stop) == 9
            correct = [r for r in good if r["accepted"] and r["identity"] == "JANE"]
            errors = sum(r["accepted"] for r in group) - len(correct)
            result.append(
                dict(
                    layout=layout,
                    mode=mode,
                    correct=len(correct),
                    errors=errors,
                    robust=[c for c in positive if sum(r["case"] == c for r in correct) == 3],
                    passed_negative=sum(not r["accepted"] for r in stop),
                    **{
                        k: quantiles([r[k] for r in good if r[k] is not None])
                        for k in ("read", "finish", "cpu", "model_ms")
                    },
                )
            )
    return result


def sources():
    files = [
        "joint.py",
        "JOINT.md",
        "pixels/binding.py",
        "pixels/read_card.py",
        "pixels/cards.py",
        "../../../src/freefall/decide/sonic.py",
        "../../../packaging/ppocr/ocr.py",
    ]
    return {p: sha256((HERE / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest() for p in files}


def run(path):
    from freefall.decide import get_decider
    from ocr import ScreenOCR

    if path.exists():
        raise FileExistsError(path)
    stamp = sources()
    pro = get_decider("sonic:pro")
    a, b = [ScreenOCR("cpu", threads=2, limit=800) for _ in range(2)]
    for ocr in (a, b):
        observe(ocr, 1, episode("practice", "reopened")[0][1])
    with ThreadPoolExecutor(max_workers=3) as pool, ThreadPoolExecutor(max_workers=1) as serial:
        models = SimpleNamespace(first=a, second=b, pro=pro, serial=serial)
        started = datetime.now().astimezone().isoformat()
        rows = [simulate(job, models, pool) for job in jobs()]
        stopped = datetime.now().astimezone().isoformat()
    assert stamp == sources()
    obj = dict(
        started=started,
        stopped=stopped,
        font=sha256(FONT.read_bytes()).hexdigest(),
        sources=stamp,
        log=rows,
        results=summarize(rows),
    )
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(obj, f, ensure_ascii=False, allow_nan=False, separators=(",", ":"))
        f.write("\n")


def verify(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert obj["sources"] == sources()
    for job, r in zip(jobs(), obj["log"], strict=True):
        assert all(r[k] == v for k, v in job.items())
        assert r["finish"] >= r["read"] + 14 and r["deadline"] <= 240
        assert r["revoked"] == (125 if r["case"] == "cancel" and r["finish"] >= 125 else None)
        ok = (
            r["identity"] is not None
            and r["match"]
            and r["choice"] == "confirm"
            and r["review"] is False
            and r["finish"] <= r["deadline"]
            and not r["revoked"]
        )
        assert r["accepted"] == ok
    assert summarize(obj["log"]) == obj["results"]
    print(obj["started"], obj["stopped"], len(obj["log"]))
    for row in obj["results"]:
        print(row)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit("joint.py run|verify file.json")
    out = Path(sys.argv[2])
    if sys.argv[1] == "run":
        run(out)
    verify(out)
