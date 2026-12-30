"""Equal-worker timing trial. Rebuild the verdict from observed text and event clocks."""

from concurrent.futures import ThreadPoolExecutor
from datetime import datetime
from hashlib import sha256
import json
from math import ceil
from pathlib import Path
from random import Random
import sys
from time import perf_counter_ns, process_time_ns
from types import SimpleNamespace

from binding import Frame
from cards import episode, FONT, CODES, NAMES
from joint import MENU, evidence, future_text, message, observe, prepare, qualify, quantiles, wait_until, sources
from reuse import same_text

HERE = Path(__file__).resolve().parent
OK = ("reopened", "fixed_fold")
NEG = ("open_fold", "open_swap", "revision", "substitution", "missing", "same_capture", "cancel", "drift", "old_dup")


def jobs():
    pairs = []
    for layout in ("wide", "compact"):
        for case in OK + NEG:
            for code in CODES if case in OK else (CODES[1],):
                pairs.append(dict(layout=layout, case=case, code=code))
    rng = Random(308)
    rng.shuffle(pairs)
    for p in pairs:
        order = ["twice", "reuse"]
        rng.shuffle(order)
        for method in order:
            yield dict(**p, method=method)


def fixture(job):
    name = job["case"]
    layout = job["layout"]
    src = {"cancel": "fixed_fold", "drift": "reopened", "old_dup": "reopened"}.get(name, name)
    packets = list(episode(layout, src))
    if name == "old_dup":
        packets[1] = packets[0]
    if name == "drift":
        packets[-1] = episode(layout, "substitution")[-1]
    return packets


def trial(ocr, pro, pool, old, packet, cancelled, code, method):
    old_obs = []
    for take in old:
        stamp, img = take()
        old_obs.append(observe(ocr, stamp, img)[0])
    start = perf_counter_ns()
    cpu = process_time_ns()
    before = [Frame(f.capture - start, f.lines) for f in old_obs]
    deadline = min(350, 240, 850 + before[0].capture / 1e6)
    planned = future_text(before, code) if before[0].capture < before[1].capture < 0 else None
    enc = pool.submit(prepare, pro, planned) if planned else None
    wait_until(start + 40_000_000)
    first, a = packet(0)
    f = pool.submit(observe, ocr, first - start, a)
    wait_until(start + 100_000_000)
    second, b = packet(1)
    same = None
    if method == "reuse":
        same = same_text(a, b)
    frame, d1 = f.result()
    if method == "twice":
        other, d2 = observe(ocr, second - start, b)
    else:
        other, d2 = Frame(second - start, frame.lines if same else ()), None
    after = [frame, other]
    name = evidence(before, after, code)
    text = message(code, name) if name else None
    read = (perf_counter_ns() - start) / 1e6
    cost = enc.result() if enc else None
    answer = None
    issued = (perf_counter_ns() - start) / 1e6
    if text and planned == text and not cancelled(issued):
        answer = pro.choose(text, MENU)
    work = (perf_counter_ns() - start) / 1e6
    wait_until(start + ceil((work + 14) * 1e6))
    now = (perf_counter_ns() - start) / 1e6
    revoke = cancelled(now)
    accept = qualify(planned, text, answer, now, deadline, revoke)
    return dict(
        cpu=(process_time_ns() - cpu) / 1e6,
        deadline=deadline,
        read=read,
        issued=issued,
        work=work,
        finish=now,
        revoke=revoke,
        same=same,
        planned=planned,
        actual=text,
        encode_ms=cost / 1e6 if cost else None,
        ocr_ns=[d1, d2],
        answer=dict(
            choice=answer.choice,
            needs_review=answer.needs_review,
            confidence=answer.confidence,
            latency_ms=answer.latency_ms,
        )
        if answer
        else None,
        identity=name,
        accepted=accept,
        frames=[dict(t=f.capture, lines=f.lines) for f in before + after],
    )


def photos(packets):
    return [sha256(img.tobytes()).hexdigest() for _, img in packets]


def run_one(ocr, pro, pool, job):
    packets = fixture(job)
    stamps = {}

    def take(index):
        token, img = packets[index]
        return stamps.setdefault(token, perf_counter_ns()), img.copy()

    def cancelled(elapsed):
        return 125 if elapsed >= 125 and job["case"] == "cancel" else None

    with pro.embedding_session():
        pro.choose("Prepare a choice menu.", MENU)
        row = trial(
            ocr,
            pro,
            pool,
            (lambda: take(0), lambda: take(1)),
            lambda i: take(2 + i),
            cancelled,
            job["code"],
            job["method"],
        )
    return dict(**job, **row, photos=photos(packets))


def check(job, r):
    packets = fixture(job)
    assert all(r[k] == v for k, v in job.items()) and photos(packets) == r["photos"]
    frames = [Frame(f["t"], tuple(tuple(x) for x in f["lines"])) for f in r["frames"]]
    old = frames[:2]
    a, b = frames[2:]
    assert old[0].capture <= old[1].capture < 0 and a.capture >= 40_000_000
    assert b.capture >= 100_000_000 or b.capture == a.capture
    for i in (0, 2):
        assert (packets[i][0] == packets[i + 1][0]) == (frames[i].capture == frames[i + 1].capture)
    if job["method"] == "reuse":
        same = same_text(packets[2][1], packets[3][1])
        assert r["same"] == same and b.lines == (a.lines if same else ()) and r["ocr_ns"][1] is None
    else:
        assert r["same"] is None and r["ocr_ns"][1] > 0
    code = job["code"]
    planned = future_text(old, code) if old[0].capture < old[1].capture else None
    name = evidence(old, [a, b], code)
    actual = message(code, name) if name else None
    assert (r["planned"], r["identity"], r["actual"]) == (planned, name, actual)
    assert r["deadline"] == min(350, 240, 850 + old[0].capture / 1e6)
    assert max(a.capture, b.capture) / 1e6 <= r["read"] <= r["issued"] <= r["work"] <= r["finish"] - 13.99999
    assert r["revoke"] == (125 if job["case"] == "cancel" and r["finish"] >= 125 else None)
    needed = bool(actual and planned == actual and not (job["case"] == "cancel" and r["issued"] >= 125))
    assert bool(r["answer"]) == needed
    ans = SimpleNamespace(**r["answer"]) if needed else None
    allowed = bool(
        needed and ans.choice == "confirm" and not ans.needs_review and r["finish"] <= r["deadline"] and not r["revoke"]
    )
    assert allowed == r["accepted"]


def summarize(log):
    rows = []
    for layout in ("wide", "compact"):
        for method in ("twice", "reuse"):
            group = [r for r in log if r["layout"] == layout and r["method"] == method]
            pos = [r for r in group if r["case"] in OK]
            hits = [
                r for r in pos if r["accepted"] and r["identity"] == dict(zip(CODES, NAMES, strict=True))[r["code"]]
            ]
            errors = sum(r["accepted"] for r in group) - len(hits)
            assert len(pos) == 6 and len(group) == 15
            rows.append(
                dict(
                    layout=layout,
                    method=method,
                    correct=len(hits),
                    errors=errors,
                    complete=[k for k in OK if sum(x["case"] == k for x in hits) == 3],
                    **{k: quantiles([r[k] for r in pos]) for k in ("read", "finish", "cpu")},
                )
            )
    return rows


def stamp():
    return {
        **sources(),
        **{
            p: sha256((HERE / p).read_bytes().replace(b"\r\n", b"\n")).hexdigest()
            for p in ("audit.py", "reuse.py", "REUSE.md")
        },
    }


def run(path):
    from freefall.decide import get_decider
    from ocr import ScreenOCR

    if path.exists():
        raise FileExistsError(path)
    hashes = stamp()
    ocr = ScreenOCR("cpu", threads=2, limit=800)
    pro = get_decider("sonic:pro")
    observe(ocr, 1, episode("practice", "reopened")[0][1])
    started = datetime.now().astimezone().isoformat()
    with ThreadPoolExecutor(max_workers=2) as pool:
        log = [run_one(ocr, pro, pool, j) for j in jobs()]
    stopped = datetime.now().astimezone().isoformat()
    assert hashes == stamp()
    with path.open("x", encoding="utf-8", newline="\n") as f:
        json.dump(
            dict(
                started=started,
                stopped=stopped,
                log=log,
                results=summarize(log),
                sources=hashes,
                font=sha256(FONT.read_bytes()).hexdigest(),
            ),
            f,
            separators=(",", ":"),
            ensure_ascii=False,
        )
        f.write("\n")


def verify(path):
    obj = json.loads(path.read_text(encoding="utf-8"))
    assert obj["sources"] == stamp() and obj["font"] == sha256(FONT.read_bytes()).hexdigest()
    for job, r in zip(jobs(), obj["log"], strict=True):
        check(job, r)
    assert summarize(obj["log"]) == obj["results"]
    print(obj["started"], obj["stopped"], len(obj["log"]))
    for row in obj["results"]:
        print(row)


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 3 or sys.argv[1] not in ("run", "verify"):
        raise SystemExit("audit.py run|verify file.json")
    target = Path(sys.argv[2])
    if sys.argv[1] == "run":
        run(target)
    verify(target)
