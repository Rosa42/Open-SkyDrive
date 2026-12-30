"""A direct, completed readback may be the first view of the next copy.

This witness never supplies the next edit or a model choice. It is consumed
by the immediately following observation, even if that observation fails.
"""

from copy import deepcopy
from dataclasses import dataclass
from time import perf_counter

if __package__:
    from .field_pause import _digest
    from .field_readback import _layout, _publication
    from .field_recovery import _observed, _signature
else:
    from field_pause import _digest
    from field_readback import _layout, _publication
    from field_recovery import _observed, _signature


def _scope(form, speech, item):
    current = getattr(speech, "current", None)
    if (
        not item
        or item["kind"] != "copy"
        or not current
        or not current.final
        or not speech.ready
        or type(getattr(speech, "revision", None)) is not int
        or speech.discontinuities != form.audio_generation
        or form.pending
        or form.deferred
        or form.unresolved
        or form.overflow
        or form.revalidating
        or form.paused_panel
        or form.comparison
        or form.committed
        or any(v.id not in form.handled for v in speech.sentences)
        or item["token"] in form.sent
        or item["token"] in form.verified
    ):
        return None
    key = item["row"], item["column"]
    job = form.targets.get(key)
    if not job or job[0] != "copy" or key in form.written:
        return None
    voice = job[1]
    if not voice.final or voice.id not in form.handled or voice.id != item["voice"]:
        return None
    return (
        form.version,
        form.instructions,
        deepcopy(form.plan),
        speech,
        speech.revision,
        current,
        voice,
        form.fingerprint,
        item["token"],
        tuple(item["box"]),
        tuple(item["point"]),
    )


def begin(form, speech, proof, item):
    """Only the exact identity of a normal first-batch precheck can qualify."""
    scope = _scope(form, speech, item)
    if (
        scope
        and proof.first is not None
        and proof.observed_signature == proof.signature
        and proof.token[0] in ("copy", "assign", "adjust")
        and proof.token in form.sent
    ):
        return proof.seq, proof.first, proof.token, scope
    return None


@dataclass(frozen=True)
class _View:
    seq: int
    ms: float
    stamp: tuple
    evidence: tuple


def _view(form, image, state, speech, grid, fields, item, sources):
    scope = _scope(form, speech, item)
    panel = form.panel
    if (
        not scope
        or not panel
        or len(sources) != 1
        or form.sent - form.verified
        or panel.fingerprint != form.fingerprint
        or panel.epoch != state["epoch"]
        or (panel.seq, panel.ms) != (state["seq"], state["ms"])
        or state.get("reset")
        or state["phase"] == "baseline"
        or not state["ms"] <= state.get("expires_ms", -1)
    ):
        return None
    key = item["row"], item["column"]
    cell = fields.get(key)
    if not cell or not cell["entry"] or cell["text"] or cell["ink"] or cell["text_ids"]:
        return None
    layout = _layout(grid)
    packet = _publication(state, grid) if layout else None
    if not packet:
        return None
    stamp, _ = packet
    source = sources[0]
    box = tuple(source.get("box", ()))
    if (
        len(box) != 4
        or any(type(v) is not int for v in box)
        or source.get("observed_row", key[0]) != key[0]
        or source["value"].strip().replace(",", "") != item["value"]
        or (source["row_label"], source["column_label"]) != key
        or not source["confidence"] >= 0.8
    ):
        return None
    hits = [o for o in state["objects"] if o.get("text") and tuple(o.get("box", ())) == box]
    if len(hits) != 1:
        return None
    obj = hits[0]
    clock = obj.get("evidence", {}).get("text", {})
    if (
        obj.get("status") not in ("observed", "tracked")
        or obj.get("id") is None
        or obj["text"].strip() != source["value"].strip()
        or (clock.get("seq"), clock.get("ms")) != stamp
        or obj.get("since", 0) > stamp[0]
        or any(clock[k] != state[k] for k in ("stream", "epoch") if k in clock)
    ):
        return None
    pixels = _digest(image, box)
    if pixels is None or perf_counter() * 1000 > state["expires_ms"]:
        return None
    return _View(
        state["seq"],
        state["ms"],
        stamp,
        (
            scope,
            panel.identity,
            panel.epoch,
            panel.digest,
            panel.register,
            layout,
            _signature(fields),
            obj["id"],
            box,
            obj["text"],
            pixels,
        ),
    )


def retain(started, form, image, state, speech, proof, grid, fields, external):
    """Called only after ordinary verification. No direct delivery or projected evidence."""
    if (
        not started
        or not form.panel
        or proof.token not in form.verified
        or proof.signature != _signature(fields)
        or proof.expected != _observed(fields)
        or form.panel.identity != proof.identity
        or form.panel.epoch != proof.epoch + 1
    ):
        return None
    rows, cols = form.fingerprint
    sources = []
    item = form._match(fields, list(rows), list(cols), external, probe=True, _source=sources)
    if begin(form, speech, proof, item) != started:
        return None
    view = _view(form, image, state, speech, grid, fields, item, sources)
    return view if view and proof.first < view.stamp[0] and proof.ms < view.stamp[1] else None


def confirms(previous, form, image, state, speech, grid, fields, item, sources):
    """A fresh normal proposal and a new visual observation remain mandatory."""
    if state["seq"] != previous.seq + 1 or not 0 < state["ms"] - previous.ms <= 250:
        return False
    view = _view(form, image, state, speech, grid, fields, item, sources)
    if not view or view.evidence != previous.evidence:
        return False
    return view.stamp == previous.stamp or (view.stamp[0] > previous.stamp[0] and view.stamp[1] > previous.stamp[1])
