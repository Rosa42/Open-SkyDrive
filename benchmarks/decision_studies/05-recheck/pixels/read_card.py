"""Group nearby fragments without assuming field locations."""

from binding import Frame


def group(lines):
    boxes = [line["box"] for line in lines]
    groups = []
    for i in sorted(range(len(lines)), key=lambda k: boxes[k][0]):
        l, t, _, b = boxes[i]
        matches = []
        for g in groups:
            _, u, r, d = boxes[g[-1]]
            h = min(d - u, b - t)
            if min(d, b) - max(t, u) >= 0.75 * h and abs(l - r) <= 0.6 * h:
                matches.append(g)
        if len(matches) == 1:
            matches[0].append(i)
        else:
            groups.append([i])
    return groups


def read(model, t, image):
    rows = model.read(image)["lines"]
    raw = tuple((r["text"], r["confidence"]) for r in rows)
    result = []
    crops = []
    for indices in group(rows):
        if len(indices) == 1:
            result.append(raw[indices[0]])
            continue
        x, y, r, b = zip(*(rows[i]["box"] for i in indices), strict=True)
        crops.append(image[min(y) : max(b), min(x) : max(r)])
    if crops:
        result.extend(model.recognize(crops))
    return Frame(t, raw), Frame(t, tuple(result))
