"""Synthetic evidence. No real source text, addresses, or answers."""

from types import SimpleNamespace
import pytest

if __package__:
    from . import field_transfer as tx, field_recovery as recovery, grid_recheck as candidate
    from .grid_recheck import agreement, fresh
else:
    import field_transfer as tx
    import field_recovery as recovery
    import grid_recheck as candidate
    from grid_recheck import agreement, fresh


def build(nrows=7, ncols=6, merged=3, reverse=False):
    # Independent full view and two cropped, coarser measurements.
    xs = [110 + 90 * j for j in range(ncols + 1)]
    ys = [40 + 40 * i for i in range(nrows + 1)]
    uid = 0
    source = dict(ms=500, seq=7, stream="local", epoch=4)
    objects = []

    def base(xx, yy, hr, hc, reason):
        return dict(
            source=dict(source),
            box=[xx[0], yy[0], xx[-1], yy[-1]],
            x_edges=xx,
            y_edges=yy,
            header_rows=hr,
            header_cols=hc,
            partial=True,
            rows=len(yy) - 1,
            cols=len(xx) - 1,
            ambiguous=False,
            reason=reason,
            cells=[],
        )

    cols = [0, 1] if not reverse else [ncols - 1, ncols - 2]
    index = base(xs, ys, [0, 1], cols, "observed")
    index["body_box"] = [xs[0] if reverse else xs[2], ys[2], xs[-3] if reverse else xs[-1], ys[-1]]
    for i in range(nrows):
        for j in range(ncols):
            uid += 1
            box = [xs[j], ys[i], xs[j + 1], ys[i + 1]]
            text = "z" + str(uid)
            index["cells"].append(
                dict(
                    row=i,
                    col=j,
                    text_ids=[uid],
                    text=text,
                    ink=True,
                    ambiguous=False,
                    box=box,
                    header=i < 2 or j in cols,
                )
            )
            objects.append(
                dict(
                    id=uid,
                    text=text,
                    box=[xs[j] + 3, ys[i] + 4, xs[j + 1] - 3, ys[i + 1] - 4],
                    since=4,
                    status="observed",
                    evidence={"text": dict(seq=6, ms=450)},
                )
            )
    split = ncols // 2
    xx = xs[:split] + xs[split + 1 :]
    yy = [ys[2], *ys[2 + merged :]]

    def coarse(wide):
        cuts = [15, 98, *xx, xx[-1] + 33] if wide else [*xx, xx[-1] + 22]
        t = base(cuts, yy, [] if wide else [0], [], "unclassified" if wide else "observed")
        for i, (top, bottom) in enumerate(zip(yy, yy[1:])):
            for j, (left, right) in enumerate(zip(cuts, cuts[1:])):
                parts = [c for c in index["cells"] if left <= c["box"][0] < right and top <= c["box"][1] < bottom]
                ids = [uid for c in parts for uid in c["text_ids"]]
                text = " ".join(c["text"] for c in parts)
                t["cells"].append(
                    dict(
                        row=i,
                        col=j,
                        text_ids=ids,
                        text=text,
                        ink=bool(ids),
                        ambiguous=False,
                        header=i in t["header_rows"],
                        box=[left, top, right, bottom],
                    )
                )
        return t

    state = dict(source, width=xs[-1] + 150, height=ys[-1] + 40, expires_ms=620, objects=objects)
    return state, index, coarse(False), coarse(True)


def one(table, i, j):
    return next(c for c in table["cells"] if c["row"] == i and c["col"] == j)


@pytest.mark.parametrize("nrows,ncols,merged", [(6, 5, 2), (7, 6, 3), (9, 7, 4)])
@pytest.mark.parametrize("reverse", [False, True])
def test_duplicate_fragments_require_independent_coverage(nrows, ncols, merged, reverse):
    state, index, a, b = build(nrows, ncols, merged, reverse)
    assert agreement(index, [a, b]) and agreement(index, [b, a])
    assert fresh(state, index, 3, 260) == (6, 450)


@pytest.mark.parametrize(
    "fault",
    [
        "no_gutter",
        "no_peer",
        "third",
        "real_label",
        "ambiguous",
        "extra_header",
        "crop",
        "boundary",
        "unread",
        "wrong_id",
        "unrelated",
        "merged_column",
        "missing_ink",
        "sliver_text",
        "sliver_ambiguous",
        "missing_row",
        "wrong_cell",
        "unexplained",
        "outside",
        "partial",
        "ambiguous_core",
        "missing_axis",
        "flat",
    ],
)
def test_conflicting_grid_is_not_an_explanation(fault):
    state, index, a, b = build()
    grids = [a, b]
    if fault == "no_gutter":
        one(b, 0, 1)["ink"] = True
    if fault == "no_peer":
        grids = [a]
    if fault == "third":
        grids.append(dict(a))
    if fault == "real_label":
        a["header_cols"] = [0]
    if fault == "extra_header":
        a["header_rows"].append(1)
    if fault == "ambiguous":
        one(a, 0, 1)["ambiguous"] = True
    if fault == "crop":
        b["y_edges"][1] += 20
    if fault == "boundary":
        a["x_edges"][2] += 28
    if fault == "unread":
        one(index, 2, 1).update(text="", text_ids=[])
    if fault == "wrong_id":
        one(a, 0, 1)["text_ids"][0] += 100
    if fault == "unrelated":
        one(b, 0, 2)["text"] = "other"
    if fault == "merged_column":
        one(b, 0, 4)["text_ids"].pop()
    if fault == "missing_ink":
        one(b, 1, 2)["ink"] = False
    if fault == "sliver_text":
        one(a, 1, a["cols"] - 1)["text"] = "extra"
    if fault == "sliver_ambiguous":
        one(b, 1, b["cols"] - 1)["ambiguous"] = True
    if fault == "missing_row":
        a["cells"].pop(0)
    if fault == "wrong_cell":
        one(a, 0, 2)["box"][0] += 15
    if fault == "unexplained":
        one(index, 2, 3)["text_ids"].append(805)
    if fault == "outside":
        a["x_edges"][-1] += 90
    if fault == "partial":
        a["partial"] = False
    if fault == "ambiguous_core":
        one(index, 3, 2)["ambiguous"] = True
    if fault == "missing_axis":
        index["header_cols"] = []
    if fault == "flat":
        one(index, 3, 2)["ink"] = False
    assert not agreement(index, grids)


@pytest.mark.parametrize(
    "fault",
    [
        "stale",
        "future",
        "mixed",
        "duplicate",
        "unplaced",
        "motion",
        "identity",
        "ink",
        "wrong_position",
        "changed",
        "payload",
        "missing",
        "stream",
        "raw",
        "extra_digit",
        "tiny_body_spill",
        "mixed_stream",
        "mixed_epoch",
        "other_layout",
    ],
)
def test_reading_is_independent_and_current(fault):
    state, index, a, b = build()
    obj = state["objects"][0]
    if fault == "stale":
        state["ms"] += 1250
    if fault == "future":
        obj["evidence"]["text"]["seq"] = 9
    if fault == "mixed":
        obj["evidence"]["text"]["seq"] = 5
    if fault == "duplicate":
        state["objects"].append(dict(obj))
    if fault == "unplaced":
        obj["box"] = None
    if fault == "motion":
        obj["status"] = "moved"
    if fault == "identity":
        one(index, 0, 0)["text_ids"] = [99]
    if fault == "ink":
        one(index, 0, 0)["ink"] = False
    if fault == "wrong_position":
        obj["box"] = state["objects"][1]["box"]
    if fault == "changed":
        obj["text"] = "changed"
    if fault == "payload":
        obj["evidence"] = {}
    if fault == "missing":
        state["objects"].pop()
    if fault == "stream":
        index["source"]["stream"] = "other"
    if fault == "raw":
        state["objects"].append(dict(obj, id=88))
    if fault == "extra_digit":
        one(index, 2, 2)["text_ids"].append(88)
    if fault == "tiny_body_spill":
        state["objects"].append(dict(obj, id=923, box=[78, 130, 111, 144]))
    if fault == "mixed_stream":
        obj["evidence"]["text"]["stream"] = "incompatible"
    if fault == "mixed_epoch":
        obj["evidence"]["text"]["epoch"] = 99
    if fault == "other_layout":
        one(index, 2, 3)["box"][2] += 2
    assert not fresh(state, index, 3, 260)


@pytest.mark.parametrize(
    "fault",
    [
        "none",
        "ordinary",
        "direct",
        "wrong_owner",
        "stream",
        "epoch",
        "time",
        "gap",
        "same_batch",
        "different_pixels",
        "two_missing",
        "wrong_value",
        "other_change",
        "unread_target",
        "same_row",
        "missing_name",
        "speech",
        "revised",
        "late",
        "expired",
        "measurement",
    ],
)
def test_only_two_confirmed_receipts_can_verify(monkeypatch, fault):
    import copy
    import numpy as np

    before, prior, _, _ = build()
    voice = SimpleNamespace(ready=True, discontinuities=0, revision=37)
    image = np.full((before["height"], before["width"], 3), 150, np.uint8)

    def word(index, state, i, j, new):
        cell = one(index, i, j)
        (uid,) = cell["text_ids"]
        obj = next(o for o in state["objects"] if o["id"] == uid)
        cell["text"] = obj["text"] = new
        if not new:
            state["objects"].remove(obj)
            cell["text_ids"] = []

    def label(index):
        for cell in index["cells"]:
            cell["entry"] = False
            if cell["header"]:
                continue
            cell["row_labels"] = [one(index, cell["row"], col)["text"] for col in index["header_cols"]]
            cell["column_labels"] = [one(index, row, cell["col"])["text"] for row in index["header_rows"]]
            cell["row_label"] = cell["row_labels"][-1]
            cell["column_label"] = cell["column_labels"][-1]

    for row in range(2, prior["rows"]):
        word(prior, before, row, 0, str(row + 4))
        x, y, r, b = one(prior, row, 0)["box"]
        image[y + 5 : b - 5, x + 12 : x + 16] = 63
    label(prior)
    target = one(prior, 3, 2)
    key = target["row_label"], target["column_label"]
    offer = dict(kind="copy", row=key[0], column=key[1], value="712", token=("copy", *key, "712", 12))
    proof = recovery.expectation(before, voice, tx.get_fields(prior), offer, prior, image)
    witness = candidate.Witness.capture(proof, before, prior, voice)
    assert witness
    baseline = dict(before, epoch=5, seq=8, ms=860, expires_ms=960, reset="time_gap")
    assert proof.follows(baseline, voice, image)
    if fault == "wrong_owner":
        proof = copy.copy(proof)
    if fault == "speech":
        voice.ready = False
    if fault == "revised":
        voice.revision += 1
    ordinary = dict(reason="observed" if fault == "ordinary" else "competing_grids", ambiguous=True)
    for k in range(2):
        state, grid = copy.deepcopy((before, prior))
        state.update(epoch=5, seq=9 + k, ms=940 + 85 * k, expires_ms=1200)
        if fault == "stream":
            state["stream"] = "elsewhere"
        if fault == "epoch":
            state["epoch"] += 1
        if fault == "time":
            state["ms"] += 1000
        if fault == "gap":
            state["seq"] += 1
        if fault == "late":
            state["ms"] += 3500
        if fault == "expired":
            state["expires_ms"] = state["ms"] - 1
        grid["source"] = {s: state[s] for s in prior["source"]}
        stamp = dict(ms=865 + (0 if fault == "same_batch" else 80 * k), seq=8 + (0 if fault == "same_batch" else k))
        for obj in state["objects"]:
            obj["evidence"]["text"] = dict(stamp)
        word(grid, state, 3, 2, "701" if fault == "wrong_value" else "" if fault == "unread_target" else "712")
        word(grid, state, 3 if fault == "same_row" else 5, 0, "")
        if fault == "two_missing":
            word(grid, state, 4, 0, "")
        if fault == "other_change":
            word(grid, state, 4, 3, "different")
        if fault == "missing_name":
            word(grid, state, 5, 1, "")
        if fault == "different_pixels":
            x, y, *_ = one(grid, 5, 0)["box"]
            image[y + 2, x + 3, 1] ^= 1
        label(grid)
        measurement = (image.copy() if fault == "measurement" else image, image, [])
        monkeypatch.setattr(candidate, "measured", lambda *args, measured=grid: measured)
        result = witness.check(proof, image, state, voice, ordinary, measurement, direct=fault == "direct")
        if fault == "none":
            assert result == ("verified" if k else "wait")
        else:
            assert result != "verified"
        if result is None:
            break


@pytest.mark.parametrize(
    "fault", ["none", "image", "frame", "measurement", "duplicate", "old_layout", "partial", "reset"]
)
def test_conflict_carrier_is_local_to_one_call(fault):
    import numpy as np

    state, index, a, b = build()
    image = np.zeros((state["height"], state["width"], 3), np.uint8)
    measurement = (image, image, [None, None])
    owner = image.copy() if fault == "image" else image
    source = dict(state) if fault == "frame" else state
    data = (image, image, [None, None]) if fault == "measurement" else measurement
    evidence = [(owner, source, data, index, (a, b))]
    if fault == "duplicate":
        evidence += evidence
    if fault == "partial":
        measurement[2].pop()
    if fault == "reset":
        state["reset"] = "time_gap"
    previous = candidate._layout(index) if fault != "old_layout" else ((1, 2, 3, 4),)
    observed = candidate.measured(image, state, measurement, previous, 3, 260, evidence)
    assert (observed is index) == (fault == "none")
