"""Generated BGR grids and OCR observations, independent of any application."""

from copy import deepcopy
import json

import cv2 as cv
import numpy as np
import pytest

from freefall.perception.table_grid import analyze_table, measure_grid


def test_parallel_measurement_is_bound_to_one_frame():
    im, state, *_ = grid()
    m = measure_grid(im)
    assert analyze_table(im, state, measurement=m) == analyze_table(im, state)
    assert analyze_table(im.copy(), state, measurement=m)["reason"] == "different_frame"


def grid(rows=5, cols=4, scale=1, top=True, side=True, ocr=True, width=1):
    xs = [72] + [72 + sum(80 + (k % 3) * 17 for k in range(j)) for j in range(1, cols + 1)]
    ys = [65] + [65 + 49 + 42 * i for i in range(rows)]
    im = np.full((ys[-1] + 67, xs[-1] + 100, 3), 42, np.uint8)
    objects = []
    for i, (t, b) in enumerate(zip(ys, ys[1:])):
        for j, (l, r) in enumerate(zip(xs, xs[1:])):
            marked = (top and i == 0) or (side and j == 0)
            im[t:b, l:r] = (114, 84, 75) if marked else (25, 41, 60)
            value = f"C{j}" if top and i == 0 else f"R{i}" if side and j == 0 else ""
            if i == 1 and j == 1:
                value = "Z8"
            if not value:
                continue
            (w, h), _ = cv.getTextSize(value, 0, 0.61, 1)
            x, y = (l + r - w) // 2, (t + b + h) // 2
            cv.putText(im, value, (x, y), 0, 0.61, (231, 223, 195), 1, cv.LINE_AA)
            if ocr:
                objects.append(
                    dict(id=10 + i * cols + j, box=[x - 1, y - h - 2, x + w + 1, y + 3], text=value, status="observed")
                )
    for x in xs:
        cv.line(im, (x, ys[0]), (x, ys[-1]), (174, 183, 210), width)
    for y in ys:
        cv.line(im, (xs[0], y), (xs[-1], y), (174, 183, 210), width)
    if scale != 1:
        im = cv.resize(im, None, fx=scale, fy=scale, interpolation=cv.INTER_AREA if scale < 1 else cv.INTER_LINEAR)
        for obj in objects:
            obj["box"] = [round(v * scale) for v in obj["box"]]
    state = dict(
        width=im.shape[1], height=im.shape[0], stream="s", seq=11, epoch=1, ms=562, expires_ms=650, objects=objects
    )
    return im, state, [round(x * scale) for x in xs], [round(y * scale) for y in ys]


@pytest.mark.parametrize(
    "rows,cols,scale,invert,width",
    [(4, 6, 1, False, 1), (6, 3, 1, True, 2), (5, 4, 0.75, False, 1), (4, 5, 2, True, 1), (7, 4, 1.5, False, 2)],
)
def test_variable_pitch_polarity_and_scale(rows, cols, scale, invert, width):
    im, state, xs, ys = grid(rows, cols, scale, width=width)
    if invert:
        im = 255 - im
    original = im.copy()
    before = deepcopy(state)
    r = analyze_table(im, state)
    assert np.array_equal(im, original) and before == state
    assert r["reason"] == "observed" and not r["ambiguous"]
    assert r["rows"] == rows and r["cols"] == cols and len(r["cells"]) == rows * cols
    assert r["x_edges"] == pytest.approx(xs, abs=3)
    assert r["y_edges"] == pytest.approx(ys, abs=3)
    assert r["source"]["seq"] == 11 and r["source"]["epoch"] == 1
    assert r["header_rows"] == [0] and r["header_cols"] == [0]
    assert r["cells"][0]["role"] == "corner"
    assert r["cells"][cols]["role"] == "row_header" and r["cells"][1]["role"] == "column_header"
    assert r["cells"][cols + 1]["role"] == "occupied"
    entries = [c for c in r["cells"] if c["entry"]]
    assert len(entries) == (rows - 1) * (cols - 1) - 1
    for c in entries:
        i, j = c["row"], c["col"]
        assert c["center"] == pytest.approx([(xs[j] + xs[j + 1]) / 2, (ys[i] + ys[i + 1]) / 2], abs=3)
        assert c["row_label"] == f"R{i}" and c["column_label"] == f"C{j}"
        assert not c["header"] and c["text"] == ""
    json.dumps(r, allow_nan=False)


@pytest.mark.parametrize("top,side", [(True, False), (False, True), (True, True)])
def test_visual_headers_and_occupied_cells_survive_absent_ocr(top, side):
    im, state, *_ = grid(top=top, side=side, ocr=False)
    r = analyze_table(im, state)
    assert r["header_rows"] == ([0] if top else [])
    assert r["header_cols"] == ([0] if side else [])
    assert r["cells"][r["cols"] + 1]["role"] == "occupied"
    assert r["cells"][-1]["entry"] and not any(c["text"] for c in r["cells"])


def test_sparse_ocr_does_not_fill_missing_labels_or_erase_ink():
    im, state, xs, ys = grid()
    state["objects"] = [o for o in state["objects"] if o["text"] in ("C2", "R3")]
    state["objects"].append(dict(id=235, box=[xs[2], ys[3], xs[3], ys[4]], status="tracked"))
    r = analyze_table(im, state)
    cell = r["cells"][3 * r["cols"] + 2]
    assert cell["row_label"] == "R3" and cell["column_label"] == "C2" and cell["id"] == 235
    assert r["cells"][r["cols"] + 1]["role"] == "occupied"
    assert r["cells"][-1]["row_label"] == r["cells"][-1]["column_label"] == ""


def test_compression_noise_does_not_fill_the_margins():
    im, state, *_ = grid(4, 5, ocr=False)
    packet = cv.imencode(".jpg", im, [cv.IMWRITE_JPEG_QUALITY, 85])[1]
    r = analyze_table(cv.imdecode(packet, cv.IMREAD_COLOR), state)
    assert sum(c["entry"] for c in r["cells"]) == 11
    assert r["cells"][6]["role"] == "occupied"


def test_opposite_edges_are_found_from_style_without_forcing_an_origin():
    im, state, *_ = grid(rows=6, cols=5, ocr=False)
    r = analyze_table(cv.flip(im, -1), state)
    assert r["header_rows"] == [5] and r["header_cols"] == [4]
    assert r["cells"][0]["entry"] and r["cells"][-1]["role"] == "corner"


def test_contradictory_ocr_and_text_spanning_cells_do_not_create_targets():
    im, state, xs, ys = grid()
    src = next(o for o in state["objects"] if o["text"] == "C1")
    state["objects"].append(dict(src, id=931, text="Other"))
    state["objects"].append(dict(id=932, text="wide", box=[xs[2] + 30, ys[2] + 4, xs[3] + 30, ys[3] - 8]))
    r = analyze_table(im, state)
    for c in r["cells"]:
        if c["col"] == 1 or (c["row"] == 2 and c["col"] in (2, 3)):
            assert not c["entry"]
    assert r["cells"][1]["ambiguous"]
    assert r["cells"][-1]["entry"]


def test_blank_lattice_has_geometry_but_no_entry_authority():
    im, state, xs, ys = grid(top=False, side=False, ocr=False)
    im[ys[1] + 2 : ys[2] - 2, xs[1] + 2 : xs[2] - 2] = (25, 41, 60)
    r = analyze_table(im, state)
    assert r["reason"] == "unclassified" and r["box"]
    assert not any(c["header"] or c["entry"] for c in r["cells"])


def test_disjoint_button_array_and_unruled_text_are_not_a_table():
    im = np.full((378, 625, 3), 65, np.uint8)
    for i in range(4):
        for j in range(5):
            x, y = 48 + j * 110, 42 + i * 80
            cv.putText(im, f"X{i + j}", (x + 10, y + 30), 0, 0.54, (170, 148, 196), 2)
    assert not analyze_table(im, {})["cells"]
    for i in range(4):
        for j in range(5):
            x, y = 48 + j * 110, 42 + i * 80
            cv.rectangle(im, (x, y), (x + 78, y + 47), (141, 99, 73), 2)
    assert not analyze_table(im, {})["cells"]


def test_partial_separator_and_competing_grids_are_not_completed_by_guessing():
    im, state, xs, ys = grid()
    twin = analyze_table(np.hstack([im, im]), {})
    assert twin["reason"] == "competing_grids" and twin["ambiguous"] and not twin["cells"]
    im[ys[2] + 1 : ys[3], xs[2] - 4 : xs[2] + 5] = (25, 41, 60)
    assert not analyze_table(im, state)["cells"]
    state["height"] += 1
    assert analyze_table(im, state)["reason"] == "size_mismatch"


def layered(partial=False):
    """Indented data region within a larger indexed grid."""
    im = np.full((593, 937, 3), 27, np.uint8)
    xs = [39, 99, 230, 315, 426, 518, 591, 714, 839]
    ys = [62, 95, 145, 195, 245, 295, 345, 395, 445, 495]
    objects = []
    for i, (t, b) in enumerate(zip(ys, ys[1:])):
        for j, (l, r) in enumerate(zip(xs, xs[1:])):
            tone = (83, 69, 97)
            value = ""
            if not i or not j:
                tone = (133, 94, 74)
                value = f"K{i + j}"
            elif i == 1 and j <= 5:
                tone = (26, 158, 120)
                value = f"M{j}"
            elif j == 1 and i <= 5:
                tone = (108, 105, 64)
                value = f"V{i}"
            elif (i, j) == (4, 3):
                value = "N"
            im[t:b, l:r] = tone
            if value:
                x, y = (l + r) // 2 - 11, (t + b) // 2 + 6
                cv.putText(im, value, (x, y), 0, 0.56, (245, 251, 253), 1, cv.LINE_AA)
                objects.append(dict(id=100 * i + j, box=[x - 1, y - 14, x + 25, y + 2], text=value))
    border = (207, 221, 234)
    for k, x in enumerate(xs):
        if partial and 2 <= k < 6:
            cv.line(im, (x, ys[0]), (x, ys[1]), border)
            cv.line(im, (x, ys[6]), (x, ys[-1]), border)
        else:
            cv.line(im, (x, ys[0]), (x, ys[-1]), border)
    for k, y in enumerate(ys):
        start = xs[6] if partial and 2 < k < 6 else xs[0]
        cv.line(im, (start, y), (xs[-1], y), border)
    return im, dict(objects=objects), xs, ys


@pytest.mark.parametrize("partial", [False, True])
@pytest.mark.parametrize("invert", [False, True])
def test_index_and_content_headers_define_a_smaller_labeled_body(partial, invert):
    im, state, xs, ys = layered(partial)
    r = analyze_table(255 - im if invert else im, state)
    assert r["partial"] is partial
    assert r["reason"] == "observed" and r["header_rows"] == [0, 1] and r["header_cols"] == [0, 1]
    assert r["body_box"] == pytest.approx([xs[2], ys[2], xs[6], ys[6]], abs=3)
    entries = [c for c in r["cells"] if c["entry"]]
    assert len(entries) == 15
    for c in entries:
        i, j = c["row"], c["col"]
        assert 2 <= i <= 5 and 2 <= j <= 5 and (i, j) != (4, 3)
        assert c["row_labels"] == [f"K{i}", f"V{i}"] and c["column_labels"] == [f"K{j}", f"M{j}"]
        assert c["row_label"] == f"V{i}" and c["column_label"] == f"M{j}"
        assert all(0 < x < 1 for x in c["relative"])


def test_competing_header_margins_suppress_entry_hints():
    im, state, xs, ys = grid(6, 5, side=False, ocr=False)
    for a, b in zip(xs, xs[1:]):
        im[ys[-2] + 1 : ys[-1], a + 1 : b] = (114, 84, 75)
        cv.putText(im, "R", (a + 15, ys[-1] - 9), 0, 0.62, (226, 230, 249), 1, cv.LINE_AA)
    r = analyze_table(im, state)
    assert r["reason"] == "ambiguous_headers" and r["ambiguous"]
    assert r["body_box"] is None and not any(c["entry"] for c in r["cells"])


def _interrupted():
    """Row edges are faint on the index and interrupted over styled fields."""
    im, state, xs, ys = layered(True)
    im[ys[0] + 2 : ys[1] - 2, xs[0] + 2 : xs[1] - 2] = (133, 94, 74)
    state["objects"] = [o for o in state["objects"] if o["id"] != 0]
    for k in (3, 4, 5):
        cv.line(im, (xs[0], ys[k]), (xs[1], ys[k]), (143, 104, 84))
    for k in (3, 4):
        im[ys[k] - 1 : ys[k] + 2, xs[6] + 2 : xs[-1] - 2] = (83, 69, 97)
    return im, state, xs, ys


@pytest.mark.parametrize("invert", [True, False])
def test_full_index_overrides_an_aligned_lattice_with_a_false_merged_row(invert):
    im, state, xs, ys = _interrupted()
    if invert:
        im = 255 - im
    m = measure_grid(im)
    assert len(m[2]) == 1 and m[2][0][3] and len(m[2][0][1]) < len(ys)
    r = analyze_table(im, state, measurement=m)
    assert r["partial"] and not r["ambiguous"]
    assert r["x_edges"] == pytest.approx(xs, abs=3)
    assert r["y_edges"] == pytest.approx(ys, abs=3)
    assert r["header_rows"] == [0, 1] and r["header_cols"] == [0, 1]
    assert r["body_box"] == pytest.approx([xs[2], ys[2], xs[6], ys[6]], abs=3)
    assert len([c for c in r["cells"] if c["entry"]]) == 15
    assert not r["cells"][4 * r["cols"] + 3]["entry"]


def test_missing_index_transcript_needs_both_visual_rules_and_an_independent_label():
    im, state, xs, ys = _interrupted()
    state["objects"] = [o for o in state["objects"] if o["id"] != 400]
    r = analyze_table(im, state)
    assert r["y_edges"] == pytest.approx(ys, abs=3)
    assert r["cells"][4 * r["cols"]]["text"] == ""
    assert r["cells"][4 * r["cols"] + 2]["row_label"] == "V4"
    unlabeled = dict(objects=[o for o in state["objects"] if o["id"] // 100 != 4])
    assert analyze_table(im, unlabeled)["rows"] < len(ys) - 1
    # An adjacent name cannot manufacture a boundary missing from the index.
    im[ys[4] - 2 : ys[4] + 2, xs[0] + 1 : xs[1]] = (133, 94, 74)
    assert analyze_table(im, state)["rows"] < len(ys) - 1


@pytest.mark.parametrize("missing", [2, 3, 4])
@pytest.mark.parametrize("invert", [True, False])
def test_interrupted_column_index_still_requires_the_actual_ink_and_two_rulers(missing, invert):
    im, state, xs, ys = _interrupted()
    state["objects"] = [o for o in state["objects"] if o["id"] != missing]

    def check():
        return analyze_table(255 - im if invert else im, state)

    result = check()
    assert result["x_edges"] == pytest.approx(xs, abs=3)
    assert result["cells"][missing]["text"] == ""
    cell = result["cells"][2 * result["cols"] + missing]
    assert cell["column_labels"] == ["", f"M{missing}"] and cell["entry"]
    baseline = im.copy()
    for edge in (missing, missing + 1):
        im[:] = baseline
        im[ys[0] + 2 : ys[1] - 2, xs[edge] - 3 : xs[edge] + 3] = (133, 94, 74)
        assert check()["x_edges"] != pytest.approx(xs, abs=3)
    im[:] = baseline
    im[ys[0] + 2 : ys[1] - 2, xs[missing] + 3 : xs[missing + 1] - 3] = (133, 94, 74)
    assert check()["x_edges"] != pytest.approx(xs, abs=3)
    im[:] = baseline
    state["objects"] = [o for o in state["objects"] if o["id"] != 100 + missing]
    assert check()["x_edges"] != pytest.approx(xs, abs=3)


def test_index_labels_without_evidence_of_a_drawn_index_cannot_extend_a_grid():
    im, state, xs, ys = _interrupted()
    im[ys[4] + 3 : ys[5] - 3, xs[0] + 3 : xs[1] - 3] = (133, 94, 74)
    im[ys[4] + 17, xs[0] + 19] = 240  # an isolated noisy pixel is not a glyph
    assert analyze_table(im, state)["rows"] < len(ys) - 1


def test_current_partial_ruling_cannot_be_relocated_by_a_conflicting_index():
    im, state, xs, ys = _interrupted()
    # Shift an observed interior vertical rule only below the index strip.
    im[ys[6] + 2 : ys[-1] - 2, xs[3] - 3 : xs[3] + 4] = (83, 69, 97)
    cv.line(im, (xs[3] + 22, ys[6]), (xs[3] + 22, ys[-1]), (207, 221, 234))
    m = measure_grid(im)
    assert len(m[2]) == 1 and m[2][0][3]
    result = analyze_table(im, state, measurement=m)
    assert result["ambiguous"] and not result["cells"]


def test_right_index_with_ocr_center_jitter_uses_observed_line_pitch():
    im, state, xs, ys = _interrupted()
    width = im.shape[1]
    for o in state["objects"]:
        l, t, r, b = o["box"]
        jitter = 3 * (-1) ** (o["id"] // 100) if o["id"] % 100 == 0 else 0
        o["box"] = [width - r, t + jitter, width - l, b + jitter]
    result = analyze_table(cv.flip(im, 1), state)
    assert result["x_edges"] == pytest.approx([width - x for x in xs[::-1]], abs=3)
    assert result["y_edges"] == pytest.approx(ys, abs=3)
    assert result["header_cols"] == [len(xs) - 2, len(xs) - 3]


def test_narrow_trailing_sliver_is_excluded_only_when_unlabeled():
    im, state, xs, ys = _interrupted()
    end = xs[-1] + 32
    cv.line(im, (end, ys[1]), (end, ys[-1]), (207, 221, 234))
    for k in [1, 2, 5, 6, 7, 8, 9]:
        cv.line(im, (xs[-1], ys[k]), (end, ys[k]), (207, 221, 234))
    m = measure_grid(im)
    assert len(m[2]) == 1 and len(m[2][0][0]) == len(xs) + 1
    result = analyze_table(im, state, measurement=m)
    assert result["x_edges"] == pytest.approx(xs, abs=3)
    assert result["y_edges"] == pytest.approx(ys, abs=3)
    state["objects"].append(dict(id=2222, box=[xs[-1] + 7, ys[5] + 14, end - 6, ys[5] + 33], text="Ink"))
    conflict = analyze_table(im, state, measurement=m)
    assert conflict["ambiguous"] and not conflict["cells"]


def test_a_parallel_panel_needs_an_empty_gutter_and_consistent_interior_rules():
    from freefall.perception.table_grid import _refines

    candidate = dict(
        x_edges=[180, 245, 360, 455, 564, 682],
        y_edges=[10, 45, 88, 131, 174, 217],
        header_rows=[0, 1],
        header_cols=[0, 1],
        reason="observed",
        body_box=[360, 88, 682, 217],
    )
    cells = [dict(col=j, ink=j == 0, text="nearby" if j == 0 else "", ambiguous=False) for j in range(7)]
    local = dict(
        partial=True,
        reason="unclassified",
        x_edges=[5, 165, 180, 245, 455, 564, 682, 710],
        y_edges=[10, 45, 88, 131],
        cells=cells,
    )
    assert _refines(local, candidate)
    # Terminal width is measured relative to its immediate neighbor.
    wide = dict(candidate, x_edges=[180, 245, 360, 455, 564, 715])
    assert _refines(dict(local, x_edges=[5, 165, 180, 245, 455, 564, 715, 770]), wide)
    assert not _refines(dict(local, x_edges=[5, 165, 180, 245, 455, 564, 715, 795]), wide)
    assert not _refines(dict(local, reason="observed"), candidate)
    assert not _refines(local, dict(candidate, header_cols=[0]))
    assert not _refines(dict(local, x_edges=[5, 165, 180, 245, 480, 564, 682, 710]), candidate)
    assert not _refines(dict(local, y_edges=[10, 45, 88, 162]), candidate)
    assert not _refines(dict(local, x_edges=[5, 125, 180, 245, 455, 564, 682, 710]), candidate)
    for changes in (dict(ink=True), dict(text="adjacent"), dict(ambiguous=True)):
        assert not _refines(dict(local, cells=[*cells, dict(cells[1], **changes)]), candidate)


def test_only_jointly_compatible_unclassified_fragments_can_be_refined(monkeypatch):
    from freefall.perception import table_grid as tables

    im, state, xs, ys = _interrupted()
    _, view, fragments = tables.measure_grid(im)
    describe = tables._describe

    def unclassified(*args):
        table = describe(*args)
        if len(args) == 7:
            table.update(reason="unclassified", header_rows=[], header_cols=[], body_box=None)
        return table

    monkeypatch.setattr(tables, "_describe", unclassified)
    result = tables.analyze_table(im, state, measurement=(im, view, fragments * 2))
    assert result["y_edges"] == pytest.approx(ys, abs=3)
    assert result["x_edges"] == pytest.approx(xs, abs=3)
    altered = deepcopy(fragments[0])
    a, b = altered[0][2]
    altered[0][2] = (a + 18, b + 18)
    assert not tables.analyze_table(im, state, measurement=(im, view, [*fragments, altered]))["cells"]


def _overlapping_fragments(span, *, invert=False, gutter=False):
    """Two interrupted measurements of a styled block beside a narrow gap."""
    im, state, xs, ys = _interrupted()
    for i in range(2, 2 + span):
        if i == 4:  # Already occupied in the generated sheet.
            continue
        x, y = (xs[3] + xs[4]) // 2 - 11, (ys[i] + ys[i + 1]) // 2 + 6
        cv.putText(im, "P", (x, y), 0, 0.56, (245, 251, 253), 1, cv.LINE_AA)
        state["objects"].append(dict(id=100 * i + 3, box=[x - 1, y - 14, x + 25, y + 2], text="P"))
    observed = [ys[2], *ys[2 + span:]]
    for x in (4, 26):
        cv.line(im, (x, ys[2]), (x, ys[-1]), (207, 221, 234))
    for y in observed:
        cv.line(im, (4, y), (xs[0], y), (207, 221, 234))
    # Two occupied opposite margins make the wider measurement inconclusive.
    im[ys[2] + 1:ys[-1], xs[-2] + 1:xs[-1]] = 27
    for y in ys[2:-1]:
        for x in (11, xs[-2] + 20):
            cv.circle(im, (x, y + 19), 4, (193, 164, 188), -1)
    if span == 2:
        for j in (2, 4):
            cv.circle(im, (xs[j] + 20, ys[2] + 20), 5, (219, 161, 159), -1)
    if gutter:
        cv.circle(im, (32, ys[2] + 18), 3, (228, 207, 218), -1)
    if invert:
        im = 255 - im
    _, view, _ = measure_grid(im)

    def bands(edges, scale):
        return [(round(x * scale) - 1, round(x * scale) + 2) for x in edges]

    rx, ry = view.shape[1] / im.shape[1], view.shape[0] / im.shape[0]
    lines = cv.morphologyEx(view, cv.MORPH_GRADIENT, None)
    ink = cv.bitwise_not(cv.inRange(lines, (0, 0, 0), (12, 12, 12)))
    fragments = [
        (bands(columns, rx), bands(observed, ry), ink, True) for columns in (xs[:-1], [4, 26, *xs])
    ]
    return im, state, (im, view, fragments), xs, ys


@pytest.mark.parametrize("span", [2, 3])
@pytest.mark.parametrize("invert", [True, False])
def test_disjoint_indexed_readings_prove_a_merged_band_in_multiple_fragments(span, invert):
    im, state, measurement, xs, ys = _overlapping_fragments(span, invert=invert)
    result = analyze_table(im, state, measurement=measurement)
    assert not result["ambiguous"] and result["header_rows"] == [0, 1] and result["header_cols"] == [0, 1]
    assert result["x_edges"] == pytest.approx(xs, abs=3)
    assert result["y_edges"] == pytest.approx(ys, abs=3)
    for row in range(2, 2 + span):
        cell = result["cells"][row * result["cols"] + 3]
        assert cell["text_ids"] == [100 * row + 3] and not cell["entry"]


@pytest.mark.parametrize("conflict", ["gutter", "moved_rule", "missing_body_read", "crossed", "duplicate"])
def test_partial_classification_cannot_override_a_conflicting_or_unsupported_split(conflict):
    im, state, measurement, xs, ys = _overlapping_fragments(3, gutter=conflict == "gutter")
    if conflict == "moved_rule":
        bands = measurement[2][1][0]
        a, b = bands[5]
        bands[5] = a + 18, b + 18
    elif conflict == "missing_body_read":
        state["objects"] = [o for o in state["objects"] if o["id"] != 303]
    elif conflict == "crossed":
        state["objects"].append(dict(id=5001, text="X", box=[xs[2] + 10, ys[3] - 9, xs[2] + 31, ys[3] + 9]))
    elif conflict == "duplicate":
        obj = next(o for o in state["objects"] if o["id"] == 303)
        state["objects"].append(dict(obj, id=5002, text="R"))
    result = analyze_table(im, state, measurement=measurement)
    assert result["ambiguous"] and not result["cells"]


def test_competing_overlapping_headers_do_not_use_the_folded_text_when_index_is_missing():
    im, state, measurement, *_ = _overlapping_fragments(2)
    state["objects"] = [o for o in state["objects"] if o["id"] >= 100]
    result = analyze_table(im, state, measurement=measurement)
    assert result["reason"] == "competing_grids" and result["ambiguous"] and not result["cells"]


def _nested_fragments(invert=False):
    """The second measurement clips the row index but covers the same merged body."""
    im, state, (_, view, fragments), xs, ys = _overlapping_fragments(2, invert=invert)
    outer = fragments[0]
    columns, rows, ink, partial = outer
    inner = (columns[1:], rows.copy(), ink.copy(), partial)
    return im, state, (im, view, [outer, inner]), xs, ys


@pytest.mark.parametrize("invert, reverse", [(False, True), (True, False)])
def test_repeated_crop_of_proven_merged_rows_does_not_create_a_second_table(invert, reverse):
    im, state, measurement, xs, ys = _nested_fragments(invert)
    if reverse:
        measurement[2].reverse()
    result = analyze_table(im, state, measurement=measurement)
    assert result["reason"] == "observed" and not result["ambiguous"]
    assert result["header_rows"] == result["header_cols"] == [0, 1]
    assert result["x_edges"] == pytest.approx(xs, abs=3)
    assert result["y_edges"] == pytest.approx(ys, abs=3)
    for row in (2, 3):
        assert result["cells"][row * result["cols"] + 3]["text_ids"] == [100 * row + 3]


@pytest.mark.parametrize("fault", [
    "different_ink", "different_rule", "clipped_name", "other_span", "missing_read", "two_crops",
])
def test_clipped_reading_cannot_replace_missing_or_conflicting_evidence(fault):
    im, state, measurement, xs, ys = _nested_fragments()
    outer, inner = measurement[2]
    columns, rows, ink, _ = inner
    if fault == "different_ink":
        # A new, untranscribed stroke in an otherwise empty interior cell.
        x = (columns[2][0] + columns[3][0]) // 2
        y = (rows[2][0] + rows[3][0]) // 2
        ink[y - 5:y + 5, x - 5:x + 5] = 255
    elif fault == "different_rule":
        columns[2] = tuple(x + 6 for x in columns[2])
    elif fault == "clipped_name":
        del columns[0]
    elif fault == "other_span":
        del rows[1]
    elif fault == "missing_read":
        state["objects"] = [o for o in state["objects"] if o["id"] != 303]
    elif fault == "two_crops":
        measurement[2][0] = deepcopy(inner)
    result = analyze_table(im, state, measurement=measurement)
    assert result["reason"] == "competing_grids" and result["ambiguous"] and not result["cells"]


@pytest.mark.parametrize("fault", ["none", "outside", "labeled"])
def test_nested_far_edge_can_only_shorten_an_unlabeled_terminal_sliver(fault):
    im, state, measurement, xs, ys = _nested_fragments()
    _, view, fragments = measurement
    rx, ry = view.shape[1] / im.shape[1], view.shape[0] / im.shape[0]
    for (columns, _, ink, _), width in zip(fragments, (30, 40 if fault == "outside" else 17)):
        for x in (xs[-1], xs[-1] + width):
            columns.append((round(x * rx) - 1, round(x * rx) + 2))
        cv.circle(ink, (round((xs[-1] + 8) * rx), round((ys[2] + 25) * ry)), 3, 255, -1)
    if fault == "labeled":
        x, y = xs[-1], ys[2]
        state["objects"].append(dict(id=7503, text="Z", box=[x + 3, y + 14, x + 13, y + 28]))
    result = analyze_table(im, state, measurement=measurement)
    if fault == "none":
        assert result["reason"] == "observed" and result["x_edges"] == pytest.approx(xs, abs=3)
    else:
        assert result["reason"] == "competing_grids" and not result["cells"]


@pytest.mark.parametrize("fault", ["ambiguous_margin", "changed_ids", "different_text"])
def test_positive_conflict_in_local_cell_invalidates_a_nested_refinement(monkeypatch, fault):
    from freefall.perception import table_grid as tables

    im, state, measurement, *_ = _nested_fragments()
    describe = tables._describe

    def conflicting(*args):
        table = describe(*args)
        if len(args) == 7:
            if table["header_cols"] and fault == "ambiguous_margin":
                table["cells"][-table["cols"]]["ambiguous"] = True
            elif not table["header_cols"]:
                cell = table["cells"][table["cols"]]
                if fault == "changed_ids":
                    cell["text_ids"] = [9091]
                elif fault == "different_text":
                    cell["text"] = "U"
        return table

    monkeypatch.setattr(tables, "_describe", conflicting)
    result = analyze_table(im, state, measurement=measurement)
    assert result["reason"] == "competing_grids" and result["ambiguous"] and not result["cells"]
