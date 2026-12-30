"""Match visible numeric OCR observations to named rows and columns by alignment."""

from __future__ import annotations

from collections import defaultdict
from dataclasses import dataclass
import math
import re
import unicodedata


_WORD = re.compile(r"[^\W_]+")
_NUMBER = re.compile(r"[+\-−]?(?:\d{1,3}(?:,\d{3})+(?:\.\d+)?|\d+(?:[.,]\d+)?|\.\d+)%?")


def _canonical(value):
    return unicodedata.normalize("NFKC", value).casefold().strip()


def _names(labels):
    names = defaultdict(set)
    for label in [labels] if isinstance(labels, str) else labels:
        if isinstance(label, str) and (terms := tuple(_WORD.findall(_canonical(label)))):
            names[terms].add(label)
    return {terms: next(iter(values)) for terms, values in names.items() if len(values) == 1}


@dataclass(frozen=True)
class _Reading:
    text: str
    box: tuple
    confidence: float

    @property
    def height(self):
        return self.box[3] - self.box[1]


def _readings(rows):
    seen = {}
    for obj in rows:
        if not isinstance(obj, dict):
            continue
        box, text, score = obj.get("box"), obj.get("text"), obj.get("confidence", 1)
        if (
            not isinstance(text, str)
            or not text.strip()
            or not isinstance(box, (list, tuple))
            or len(box) != 4
            or any(type(n) is not int for n in box)
            or not (0 <= box[0] < box[2] and 0 <= box[1] < box[3])
            or type(score) not in (int, float)
            or not math.isfinite(score)
            or not 0 < score <= 1
        ):
            continue
        key = (text.strip(), tuple(box))
        seen[key] = max(score, seen.get(key, 0.0))
    return [_Reading(*key, float(conf)) for key, conf in seen.items()]


def _distance(title, value, axis):
    """Measure shared baselines or left, center and right justification."""
    l, r = title.box[axis::2]
    x, b = value.box[axis::2]
    center = abs(l + r - x - b) / 2
    height = max(title.height, value.height)
    if axis == 1:
        return center / (0.52 * min(title.height, value.height))
    # Require physical support even if a distant value is the nearest in a sparse row.
    if min(r, b) - max(l, x) < -0.15 * height:
        return math.inf
    distance = min(center, abs(l - x) + 0.10 * height, abs(r - b) + 0.10 * height)
    return distance / max(0.65 * height, 0.29 * (r - l), 0.20 * (b - x))


def _span(item, text, start, stop):
    l, t, r, b = item.box
    return _Reading(
        text[start:stop],
        (l + (r - l) * start / len(text), t, l + (r - l) * stop / len(text), b),
        item.confidence,
    )


def _joined(text, names):
    """Unseparated labels require a unique, complete segmentation."""
    if not 2 <= len(text) <= 128:
        return []
    paths = {0: [[]]}
    for i in range(len(text)):
        if i not in paths:
            continue
        for terms, label in names.items():
            if len(terms) != 1 or not text.startswith(terms[0], i):
                continue
            end = i + len(terms[0])
            options = paths.setdefault(end, [])
            for prefix in paths[i]:
                if len(options) < 2:
                    options.append([*prefix, (i, end, label)])
    found = paths.get(len(text), [])
    if len(found) != 1 or len({p[2] for p in found[0]}) != len(found[0]):
        return []
    return found[0]


def _horizontal(readings, names, numbers):
    """Resolve token spans within a joined heading without inventing a pitch."""
    for item in readings:
        text = _canonical(item.text)
        tokens = list(_WORD.finditer(text))
        terms = tuple(t.group() for t in tokens)
        if terms in names:
            yield names[terms], item, False
            continue
        if len(tokens) == 1:
            joined = [(name, _span(item, text, i, j)) for i, j, name in _joined(text, names)]
            # A word that happens to decompose into valid labels is not enough.
            if len(joined) > 1 and all(any(_distance(h, n, 0) <= 1 for n in numbers) for _, h in joined):
                for name, h in joined:
                    yield name, h, True
            continue
        if not tokens:
            continue
        spans = []
        for words, name in names.items():
            for i in range(len(terms) - len(words) + 1):
                end = i + len(words)
                if terms[i:end] == words:
                    spans.append((i, end, name))
        if not spans:
            continue
        spans.sort()
        if any(right[0] < left[1] for left, right in zip(spans, spans[1:])):
            continue
        # Unknown adjacent words may be an unrelated sentence. Require a
        # separate numeric column, or independent header and row support.
        cuts = [0, *(p for i, end, _ in spans for p in (i, end)), len(terms)]
        unknown = [
            _span(item, text, tokens[i].start(), tokens[j - 1].end()) for i, j in zip(cuts[::2], cuts[1::2]) if i < j
        ]
        if any(not any(_distance(part, n, 0) <= 1 and _distance(item, n, 1) > 1 for n in numbers) for part in unknown):
            if not any(
                tuple(_WORD.findall(_canonical(peer.text))) in names
                and (peer.box[2] <= item.box[0] or item.box[2] <= peer.box[0])
                and _distance(peer, item, 1) <= 1
                for peer in readings
            ):
                continue
            for i, end, name in spans:
                part = _span(item, text, tokens[i].start(), tokens[end - 1].end())
                supported = [n for n in numbers if _distance(part, n, 0) <= 1 and _distance(item, n, 1) > 1]
                if supported and max(n.box[1] for n in supported) >= min(n.box[3] for n in supported):
                    yield name, part, True
            continue
        for part in unknown:
            # The same observation cannot substantiate a neighbouring field
            # while also being claimed as a requested value.
            yield None, part, True
        for i, end, name in spans:
            yield name, _span(item, text, tokens[i].start(), tokens[end - 1].end()), True


def _cells(readings, numbers, horizontal, vertical, transpose):
    titles = [
        (vertical[terms], item)
        for item in readings
        if (terms := tuple(_WORD.findall(_canonical(item.text)))) in vertical
    ]
    if not titles:
        return
    aligned = {
        n: [
            (name, t)
            for name, t in titles
            if _distance(t, n, 1) <= 1 and (t.box[2] <= n.box[0] or n.box[2] <= t.box[0])
        ]
        for n in numbers
    }
    relevant = [n for n in numbers if aligned[n]]
    headers = list(_horizontal(readings, horizontal, relevant))
    for n in relevant:
        # Labels and amounts have to meet at this actual OCR box, independently
        # of their order. Never zip the sequence of values onto a header list.
        fields = [
            (name, h, merged)
            for name, h, merged in headers
            if _distance(h, n, 0) <= 1 and (h.box[3] <= n.box[1] or n.box[3] <= h.box[1])
        ]
        names = {name for name, _, _ in fields}
        if len({name for name, _ in aligned[n]}) != 1 or len(names) != 1 or None in names:
            continue
        for row, title in aligned[n]:
            for column, header, merged in fields:
                if (
                    header.box[2] > title.box[0]
                    and title.box[2] > header.box[0]
                    and header.box[3] > title.box[1]
                    and title.box[3] > header.box[1]
                ):
                    continue
                error = max(_distance(title, n, 1), _distance(header, n, 0))
                confidence = (
                    min(n.confidence, title.confidence, header.confidence)
                    * (1 - 0.06 * error)
                    * (0.96 if merged else 1)
                )
                key = (column, row) if transpose else (row, column)
                yield key, n, round(confidence, 4)


def _resolve(readings, numbers, row_names, col_names):
    cells = defaultdict(dict)
    owners = defaultdict(set)
    for horizontal, vertical, transpose in ((col_names, row_names, False), (row_names, col_names, True)):
        for key, n, confidence in _cells(readings, numbers, horizontal, vertical, transpose):
            cells[key][n] = max(confidence, cells[key].get(n, 0))
            owners[n.box].add(key)
    hits = []
    for (row, column), values in cells.items():
        if len(values) != 1:
            continue
        n, score = next(iter(values.items()))
        if len(owners[n.box]) == 1:
            hits.append(dict(row_label=row, column_label=column, value=n.text, box=list(n.box), confidence=score))
    return hits


def _similar_label(a, b):
    """Permit just one typographically confusable glyph in an alphabetic label."""
    a, b = (unicodedata.normalize("NFKC", s).strip() for s in (a, b))
    if len(a) != len(b) or len(a) < 4 or not (a.isalpha() and b.isalpha()):
        return False
    different = [{x, y} for x, y in zip(a, b) if x.casefold() != y.casefold()]
    return different == [{"I", "l"}]


def _recover(readings, numbers, row_names, col_names, hits):
    """A near spelling needs two independently established intersections."""
    by_column = defaultdict(set)
    for hit in hits:
        by_column[hit["column_label"]].add(hit["row_label"])
    verified = {col for col, rows in by_column.items() if len(rows) >= 2}
    if len(verified) < 2:
        return []
    observed = {r.text for r in readings}
    exact = {tuple(_WORD.findall(_canonical(text))) for text in observed}
    rows = set(row_names.values())
    missing = rows - {h["row_label"] for h in hits}
    aliases = {}
    spellings = {}
    for name in missing:
        if tuple(_WORD.findall(_canonical(name))) in exact:
            continue
        alternatives = [s for s in observed if _similar_label(name, s)]
        if len(alternatives) != 1:
            continue
        alias = alternatives[0]
        terms = tuple(_WORD.findall(_canonical(alias)))
        if terms in row_names or terms in col_names or sum(_similar_label(alias, n) for n in rows) != 1:
            continue
        aliases[terms] = name
        spellings[name] = alias
    if not aliases:
        return []
    candidates = _resolve(readings, numbers, {**row_names, **aliases}, col_names)
    used = {tuple(h["box"]) for h in hits}
    recovered = defaultdict(list)
    for hit in candidates:
        if hit["row_label"] in spellings and hit["column_label"] in verified and tuple(hit["box"]) not in used:
            hit["confidence"] = round(0.9 * hit["confidence"], 4)
            hit["observed_row"] = spellings[hit["row_label"]]
            recovered[hit["row_label"]].append(hit)
    return [h for group in recovered.values() if len(group) >= 2 for h in group]


def locate(rows, row_labels, column_labels):
    """Return uniquely observed values with the caller's label spelling and raw OCR digits.

    Input is the caller-filtered external data region. Each row is a mapping
    with text, source-pixel XYXY box and optional confidence in (0,1]. Labels
    may be iterables or individual strings. Omitted and ambiguous cells stay
    absent. Confidence is bounded by the weakest OCR observation. A single
    confusable letter may be reconciled only with additional grid evidence.
    """
    row_names, col_names = _names(row_labels), _names(column_labels)
    if not row_names or not col_names:
        return []
    readings = _readings(rows)
    numbers = [r for r in readings if _NUMBER.fullmatch(_canonical(r.text))]
    hits = _resolve(readings, numbers, row_names, col_names)
    hits.extend(_recover(readings, numbers, row_names, col_names, hits))
    return sorted(hits, key=lambda hit: (hit["box"][1], hit["box"][0]))
