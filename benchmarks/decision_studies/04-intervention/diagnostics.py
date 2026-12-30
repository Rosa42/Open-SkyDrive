"""Post-run evaluator diagnostics only. No new policy, threshold or sample selection."""
from collections import Counter
from dataclasses import replace
from itertools import product

from simulator import cases, branches, distance, after_deadline, prefix, MENU, BLIND, SLOT


def distinctions():
    rows = []
    for left, right, t in (("normal", "auto", 0), ("lag", "late_auto", 2),
                           ("normal", "echo", 0), ("reverse", "overwrite", 2)):
        groups = {k: Counter() for k in ("opposite", "wait", "forward")}
        for a in cases([left]):
            b = replace(a, mechanism=right)
            assert prefix(a) == prefix(b)
            x = a.start
            for i in range(t):
                oa, ob = (branches(c, x, i)[c.d] for c in (a, b))
                assert oa == ob
                x = oa.end
            p, q = branches(a, x, t), branches(b, x, t)
            for k, j in zip(groups, MENU, strict=True):
                views = zip(p[j*a.d].frames, q[j*a.d].frames, strict=True)
                delay = next((str(u.ready - t*SLOT) for u,v in views if u.pixels != v.pixels), "identical")
                groups[k][delay] += 1
        rows.append(dict(scenario=f"{left}/{right}", turn=t+1, n=24,
                         unit="pair; first different frame ready ms within turn", **groups))
    return rows


def loss_of_reachability(c, rows):
    """Exact once the reversal is permanent: one step per input plus a final wait."""
    assert c.mechanism == "reverse"
    count = 0
    for r in rows:
        count += int(bool(r["action"]))
        if r["turn"] < 2 or r["done"]:
            continue
        remaining = min(10-count, 12-r["turn"]-1)
        if distance(c, r["after"], c.goal) > remaining:
            return r["turn"], r["probe"]
    return None


def partitions():
    """Finite hypothesis set only. This is an evaluator bound, not online evidence."""
    worlds = ("normal", "auto", "echo", *BLIND)
    rows = []
    for length in (1, 2):
        for word in product(MENU, repeat=length):
            separated = 0
            for a in cases(["normal"]):
                signatures = []
                for name in worlds:
                    c = replace(a, mechanism=name)
                    x = c.start
                    stream = []
                    for i, j in enumerate(word):
                        o = branches(c, x, i)[j*c.d]
                        stream.extend(o.frames)
                        x = o.end
                    signatures.append(stream)
                assert signatures[-2] == signatures[-1]
                separated += signatures[0] not in signatures[1:]
            rows.append(dict(relative_actions=list(word), n=24, normal_separated=separated,
                             unit="layouts", versus=list(worlds[1:])))
    return rows


def diagnostics(data):
    index = {(e["case"],e["group"]): e["rows"] for e in data}
    reachability = []
    for group in ("direct1", "memory0", "memory1", "memory3"):
        exhausted = Counter()
        for c in cases(["reverse"]):
            rows = index[c.key, group]
            loss = loss_of_reachability(c, rows)
            if loss:
                exhausted[f"r{loss[0]}_" + ("probe" if loss[1] else "other")] += 1
                assert not rows[-1]["done"]
        reachability.append(dict(group=group, scenario="reverse", n=24, unit="episode", first_loss=exhausted))
    same = 0
    for c in cases(["normal"]):
        e = replace(c, mechanism="echo")
        a, b = (index[z.key, "memory1"] for z in (c, e))
        if len(a) == len(b) and all(
                u["action"] == v["action"] and
                branches(c, u["before"], i)[u["action"]].frames ==
                branches(e, v["before"], i)[v["action"]].frames
                for i, (u,v) in enumerate(zip(a,b,strict=True))):
            same += 1
        q, f = (replace(c, mechanism=m) for m in BLIND)
        assert prefix(q) == prefix(f)
        for t in range(12):
            for a, b in zip(branches(q, q.start, t).values(), branches(f, f.start, t).values(), strict=True):
                assert a.end == b.end == q.start and a.frames == b.frames
        word = [c.d] + [0]*11
        assert after_deadline(q, word) != after_deadline(f, word)
    return dict(pairs=distinctions(), finite_set=partitions(), reversal_reachability=reachability,
                identical_echo_memory1=dict(equal_histories=same, n=24, unit="paired episode"),
                blind_pairs=dict(n=24, unit="paired episode", all_actions_equal_through_ms=3600,
                                 different_after_flush=24))
