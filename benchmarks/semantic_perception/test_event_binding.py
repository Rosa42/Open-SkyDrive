from types import SimpleNamespace

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from .event_binding import EventBinding, extract, legend, _feedback
else:
    from event_binding import EventBinding, extract, legend, _feedback


def test_explicit_control_and_independent_timing():
    b = [dict(key=k, meaning="Press " + k + " for the indicated motion", heard="") for k in ("L", "Q")]
    assert not extract("Press when it starts", b)
    plan = extract("Watch at “Loading” then tap at “Go ahead”.", b)
    assert plan["trigger"] == "Go ahead" and plan["preparation"] == "Loading"
    controls = dict(groups=[[0, 1]], controls=[dict(box=[20, 60, 45, 90]), dict(box=[45, 60, 75, 90])])
    objects = [
        dict(text="Q", box=[21, 62, 25, 66]),
        dict(text="Down", box=[24, 72, 39, 82]),
        dict(text="L", box=[47, 62, 52, 67]),
        dict(text="Open", box=[53, 72, 73, 82]),
    ]
    actual = legend(controls, objects, plan["allowed"])
    assert actual["open"][0] == "l" and actual["down"][0] == "q"
    assert _feedback(dict(text="Requested · Open", box=[0, 0, 20, 20]), actual) == "open"
    for item in ("Open", "Down · Open", "Open · 500"):
        assert not _feedback(dict(text=item, box=[0, 0, 20, 20]), actual)
    objects[2]["text"] = "Q"
    assert not legend(controls, objects, plan["allowed"])


def _panel(*, vertical=False, labels=(("R", "Index"), ("K", "File"), ("D", "Copy"))):
    frame = np.full((550, 600, 3), (35, 57, 43), np.uint8)
    objects = []
    for i, (key, name) in enumerate(labels):
        x, y = (75, 36 + 150 * i) if vertical else (20 + 180 * i, 343)
        cv.rectangle(frame, (x, y), (x + 139, y + 112), (167, 130, 219), 2)
        for text, left, baseline in [(key, x + 98, y + 30), (name, x + 18, y + 89)]:
            cv.putText(frame, text, (left, baseline), cv.FONT_HERSHEY_SIMPLEX, 0.65, (244, 245, 219), 2)
            w, h = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.65, 2)[0]
            box = [left, baseline - h, left + w, baseline + 3]
            objects.append(dict(id=len(objects) + 1, status="observed", box=box, text=text))
    return frame, objects


def _observer():
    labels = {key.casefold(): f"Respond using {key}" for key in ("K", "D", "R")}
    binding = EventBinding(dict(preparation="Preview", trigger="Proceed", allowed=labels), lambda **kw: None)
    # Isolate the binding, never grant a decision or run a model.
    binding.signals = SimpleNamespace(update=lambda *_: [])
    binding.bank = SimpleNamespace(update=lambda *a, **kw: {})
    return binding


def _state(objects, seq=0):
    return dict(objects=objects, seq=seq, ms=seq * 90, epoch=0)


@pytest.mark.parametrize("vertical", [False, True])
def test_two_line_controls_use_independent_geometry_and_fresh_ocr(vertical):
    image, objects = _panel(vertical=vertical)
    binding = _observer()
    assert not binding.observe(image, _state([]))
    assert not binding.legend
    assert not binding.observe(image, _state(objects, 1))
    assert {k: v[0] for k, v in binding.legend.items()} == {"index": "r", "file": "k", "copy": "d"}
    # Both markers move to other siblings. A cached layout must not cache their associations.
    changed, rows = _panel(vertical=vertical, labels=(("D", "Index"), ("K", "File"), ("R", "Copy")))
    assert not binding.observe(changed, _state(rows, 2))
    assert binding.legend["copy"][0] == "r"
    assert binding.legend["index"][0] == "d"


def test_projected_rows_and_parent_are_not_competing_captions():
    image, objects = _panel()
    parent = dict(id=19, text="R Index", text_rows=objects[:2], box=[21, 344, 157, 453])
    binding = _observer()
    binding.observe(image, _state([parent, *objects[2:]]))
    assert binding.legend["index"][0] == "r"


def test_cached_geometry_cannot_rescue_conflicting_unread_or_stale_badge():
    image, objects = _panel()
    binding = _observer()
    event = dict(id=11, event="continued", anchor=[21, 60, 71, 88], phase="trigger")
    binding.signals.update = lambda *_: [event]
    binding.bank.update = lambda *a, **kw: {11: {"label": "index"}}
    assert binding.observe(image, _state(objects))[0]["key"] == "r"
    for seq, rows in enumerate(
        (
            objects[1:],
            [dict(objects[0], confidence=0.3), *objects[1:]],
            [dict(objects[0], status="ambiguous"), *objects[1:]],
            [dict(objects[0], status="lost"), *objects[1:]],
            [dict(objects[0], text="M"), *objects[1:]],
            [dict(objects[0], box=objects[1]["box"]), *objects[1:]],
            [*objects, dict(objects[0], text="D")],
            [*objects, dict(objects[1], text="Archive")],
        ),
        1,
    ):
        assert not binding.observe(image, _state(rows, seq))
        assert "index" not in binding.legend


def test_duplicate_label_and_unrelated_text_outside_controls():
    image, rows = _panel(labels=(("R", "Edit"), ("K", "Edit"), ("D", "View")))
    rows.append(dict(id=66, text="K", box=[60, 30, 76, 62]))
    binding = _observer()
    binding.observe(image, _state(rows))
    assert set(binding.legend) == {"view"}
    empty = np.full_like(image, 144)
    binding.observe(empty, {**_state(rows, 1), "reset": True})
    assert not binding.legend


def _timeline():
    image, controls = _panel()
    binding = _observer()
    taught = []

    def teach(ident, label):
        taught.append((ident, label))
        return True

    binding.bank.teach = teach

    def feed(seq, *, ended=(), reports=(), reset=False, issued=()):
        binding.issued.update(issued)
        events = [dict(id=k, phase="trigger", event="disappeared", reason="missing") for k in ended]
        binding.signals.update = lambda *_: events
        rows = list(controls)
        for label, sample, ms in reports:
            evidence = {} if sample is None else dict(text=dict(seq=sample, ms=ms))
            rows.append(dict(text="Result · " + label, box=[14, 38, 121, 66], evidence=evidence))
        binding.observe(image, dict(_state(rows, seq), reset=reset))

    return feed, taught


def test_delayed_report_captured_before_end_cannot_label_the_next_event():
    feed, taught = _timeline()
    # The earlier report first becomes readable on a later disappearance.
    feed(9, ended=[44], reports=[("File", 5, 450)])
    assert not taught
    feed(13, reports=[("Copy", 11, 990)])
    assert taught == [(44, "copy")]


def test_report_before_disappearance_is_not_buffered_for_a_future_event():
    feed, taught = _timeline()
    feed(7, reports=[("File", 6, 540)])
    feed(8, ended=[28])
    assert not taught


def test_capture_time_can_disambiguate_two_ended_events_at_delivery():
    feed, taught = _timeline()
    feed(5, ended=[19])
    feed(9, ended=[28], reports=[("Index", 6, 540)])
    feed(13, reports=[("Copy", 9, 810)])
    assert taught == [(19, "index"), (28, "copy")]


def test_two_eligible_events_stay_ambiguous_when_one_expires_in_transit():
    feed, taught = _timeline()
    feed(1, ended=[19])
    feed(10, ended=[28])
    feed(20, reports=[("Index", 11, 990)])
    assert not taught


@pytest.mark.parametrize("source,ms", [(None, None), (5, 720), (7, 360), (11, 990), (7, 1200)])
def test_missing_inconsistent_and_future_report_evidence_is_not_training_data(source, ms):
    feed, taught = _timeline()
    feed(6, ended=[44])
    feed(10, reports=[("Index", source, ms)])
    assert not taught


def test_simultaneous_ends_expiry_and_reset_do_not_authorize_a_label():
    feed, taught = _timeline()
    feed(7, ended=[55, 56])
    feed(9, reports=[("File", 7, 630)])
    feed(30, ended=[72])
    feed(32, reset=True, reports=[("Copy", 31, 2790)])
    feed(35, ended=[81])
    feed(55, reports=[("File", 36, 3240)])
    assert not taught


def test_issued_event_still_competes_for_a_delayed_report():
    feed, taught = _timeline()
    feed(3, ended=[21])
    feed(6, ended=[22], issued=[22])
    feed(8, reports=[("Index", 7, 630)])
    assert not taught


def test_a_persistent_status_cannot_label_more_than_one_example():
    feed, taught = _timeline()
    feed(8, ended=[28])
    feed(10, reports=[("File", 8, 720)])
    feed(11, ended=[31], reports=[("File", 8, 720)])
    feed(14, reports=[("File", 12, 1080)])
    assert taught == [(28, "file")]


@pytest.mark.parametrize("fault", ["ok", "different_vote", "stale", "ambiguous", "spent", "not_active", "concurrent"])
def test_ordered_region_vote_requires_an_independent_current_legend_and_no_dissent(fault):
    image, objects = _panel()
    binding = _observer()
    event = dict(id=11, event="continued", anchor=[21, 60, 71, 88], phase="trigger")
    rows = [event]
    if fault == "concurrent":
        rows.append(dict(event, id=12))
    binding.signals.update = lambda *_: rows
    original = "file" if fault == "different_vote" else None
    reason = "ambiguous" if fault == "ambiguous" else "weak"
    binding.bank.update = lambda *a, **kw: {11: dict(label=original, evidence=dict(reason=reason))}
    key = 9 if fault == "not_active" else 11
    binding.regional = SimpleNamespace(update=lambda *args: {key: dict(label="copy", score=0.65, evidence={})})
    lines = [dict(o, evidence=dict(text=dict(seq=0, ms=0))) for o in objects]
    if fault == "spent":
        assert binding.observe(image, dict(_state(lines, 0), stream="unit"))
        binding.issued.add(11)
        hits = binding.observe(image, dict(_state(lines, 1), stream="unit"))
    else:
        hits = binding.observe(image, dict(_state(lines, 15 if fault == "stale" else 0), stream="unit"))
    if fault == "ok":
        assert [(item["key"], item["label"]) for item in hits] == [("d", "copy")]
        assert hits[0]["proof"]["method"] == "region_motion"
    else:
        assert not hits


def test_motion_context_requires_a_complete_fresh_group_on_both_sides_of_reset():
    image, objects = _panel()
    binding = _observer()
    seen = []
    binding.bank.update = lambda *a, **kw: seen.append(kw) or {}

    def feed(seq, stamp, rows=objects, reset=None, surface=image):
        lines = [dict(o, evidence=dict(text=dict(seq=stamp, ms=stamp * 90))) for o in rows]
        state = dict(_state(lines, seq), stream="test", epoch=1 if seq < 5 else 2, reset=reset)
        binding.observe(surface, state)
        return seen[-1]

    feed(1, 1)
    first = feed(3, 2)
    assert first["stream"] == "test" and first["legend"]
    assert not feed(4, 3, rows=objects[1:])["legend"]
    binding.issued.add(18)
    result = feed(5, 3, reset="time_gap")
    assert not result["legend"] and result["reset"] == "time_gap" and not binding.issued
    assert not feed(6, 7)["legend"]
    assert feed(7, 5)["legend"] == first["legend"]
    # Control identities and positions are both significant, independent of iteration order.
    assert feed(8, 7, rows=objects[::-1])["legend"] == first["legend"]
    different, rows = _panel(labels=(("D", "Index"), ("K", "File"), ("R", "Copy")))
    assert feed(9, 8, rows=rows, surface=different)["legend"] != first["legend"]
    missing = [dict(o, evidence=dict(text=dict(seq=10))) for o in objects]
    binding.observe(image, dict(_state(missing, 10), stream="test", epoch=2))
    assert not seen[-1]["legend"]


@pytest.mark.parametrize("shift", [0, 6])
def test_recovered_examples_still_need_a_new_motion_and_remeasured_sites(shift):
    image, objects = _panel()
    log = []
    binding = EventBinding(
        dict(preparation="Preview", trigger="Proceed", allowed={c: c for c in "rkd"}),
        lambda **row: log.append(row),
    )

    def frame(seq, *, motion=None, end=False, reset=None, visible=True):
        offset = shift if seq >= 9 else 0
        view = np.roll(image, offset, axis=1)
        events = []
        ms = 60 * seq + (250 if seq >= 8 else 0)
        stamp = dict(text=dict(seq=seq, ms=ms))
        rows = [
            dict(o, box=[v + offset if i % 2 == 0 else v for i, v in enumerate(o["box"])], evidence=stamp)
            for o in objects
            if visible
        ]
        if motion is not None:
            cv.circle(view, (120 + 9 * motion, 190), 15, (150, 216, 235), -1)
            events.append(dict(id=42 if seq < 8 else 99, phase="trigger", event="continued", anchor=[3, 4, 26, 32]))
        if end:
            events.append(dict(id=42, phase="trigger", event="disappeared", reason="missing"))
            rows.append(dict(text="Shown · File", evidence=stamp, box=[23, 30, 121, 72]))
        binding.signals = SimpleNamespace(update=lambda *_: events)
        state = dict(_state(rows, seq), ms=ms, stream="test", epoch=1 if seq < 8 else 2, reset=reset)
        return binding.observe(view, state)

    frame(0)
    for i in range(5):
        assert not frame(i + 1, motion=i)
    frame(6, end=True)
    assert any(row["event"] == "event_example" for row in log)
    frame(7)
    assert not frame(8, reset="time_gap", visible=False)
    assert not frame(9)
    assert not frame(10, motion=0)
    for i in range(1, 5):
        possible = frame(10 + i, motion=i)
    if shift:
        assert not possible
    else:
        assert possible[0]["label"] == "file" and possible[0]["id"] == 99
        assert possible[0]["proof"]["evidence"]["example_id"] is None


def _feedback_surface(label=None):
    view, controls = _panel()
    text = f"Seen: {label}"
    width = cv.getTextSize(text, cv.FONT_HERSHEY_SIMPLEX, 0.82, 2)[0][0]
    row = dict(text=text, box=[45, 66, 55 + width, 102], confidence=0.95)
    if label:
        cv.putText(view, row["text"], (50, 95), cv.FONT_HERSHEY_SIMPLEX, 0.82, (233, 238, 246), 2)
    return view, controls, row


def _stream():
    from freefall.perception.semantic import SemanticStream

    return SemanticStream("panel", detector=lambda *_a, **_kw: [])


def test_accepted_text_is_detached_and_only_shows_the_new_direct_receipts():
    stream = _stream()
    image, controls, report = _feedback_surface("File")
    stream.feed(image, 0)
    sample = stream.sample(image)
    packet = stream.feed(image, 90)
    assert stream.annotate(sample, [report, dict(controls[0], confidence=0.2)], kind="text") == 1
    (item,) = stream.accepted_text(sample)
    assert item["text"] == report["text"] and not packet["objects"]
    assert item["evidence"] == {"text": {"ms": 0, "seq": 0}}
    item["box"][0] = 20
    item["evidence"]["text"]["seq"] = 60
    assert stream.accepted_text(sample)[0]["box"] == report["box"]
    newer = stream.sample(image)
    assert stream.annotate(newer, [controls[0]], kind="text") == 1
    assert not stream.accepted_text(sample)
    (direct,) = stream.accepted_text(newer)
    assert direct["text"] == controls[0]["text"]
    delivered = stream.feed(image, 180)["objects"]
    assert len(delivered) == 2 and any(o["evidence"]["text"]["seq"] == 0 for o in delivered)
    stream.feed(image, 650)
    assert not stream.accepted_text(newer)


def test_active_batch_count_cannot_prove_a_disappeared_receipt():
    stream = _stream()
    image, controls, report = _feedback_surface("File")
    stream.feed(image, 0)
    sample = stream.sample(image)
    image, _, _ = _feedback_surface()
    stream.feed(image, 90)
    assert stream.annotate(sample, [controls[0], report], kind="text") == 1
    assert [row["text"] for row in stream.accepted_text(sample)] == [controls[0]["text"]]


def _delivery():
    stream = _stream()
    binding = _observer()
    log, taught, samples = [], [], {}
    binding.log = lambda **row: log.append(row)

    def teach(ident, name):
        taught.append((ident, name))
        return True

    binding.bank.teach = teach

    def step(seq, name=None, *, ended=(), submit=None, more=(), old=(), reset=False, observe=True):
        image, controls, report = _feedback_surface(name)
        packet = stream.feed(image, seq * 90)
        packet["objects"].extend(controls)
        packet["objects"].extend(old)
        samples[seq] = (stream.sample(image), report)
        if reset:
            packet["reset"] = "time_gap"
        if submit is not None:
            sample, reading = samples[submit]
            rows = [reading, controls[0], *more]
            stream.annotate(sample, rows, kind="text")
            binding.submit_text(packet, sample, stream.accepted_text(sample), rows)
        events = [dict(id=k, phase="trigger", event="disappeared", reason="missing") for k in ended]
        binding.signals.update = lambda *_: events
        if observe:
            assert not binding.observe(image, packet)
        return packet

    step(0)
    return step, taught, log, binding


def test_first_report_visible_on_delivery_then_replaced_before_next_frame():
    step, taught, log, _ = _delivery()
    step(1, "File", ended=[41])
    packet = step(2, "File", submit=1)
    assert not any("Seen" in row.get("text", "") for row in packet["objects"])
    assert taught == [(41, "file")]
    assert log[-1]["report_seq"] == 1 and log[-1]["seq"] == 2 and log[-1]["on_delivery"]
    step(3, "Copy", ended=[57])
    step(4, "Copy", submit=3)
    assert taught == [(41, "file"), (57, "copy")]


def test_direct_result_can_never_be_a_second_observation_or_repeat_label():
    step, taught, _, _ = _delivery()
    step(1, "File", ended=[41])
    step(2, "File", submit=1)
    step(3, "File", ended=[57])
    step(4, "File", submit=3)
    step(5)
    assert taught == [(41, "file")]


def test_same_word_in_two_status_regions_is_not_unique():
    step, taught, _, _ = _delivery()
    step(1, "File", ended=[41])
    prior = dict(id=71, box=[320, 80, 481, 122], text="Seen: File", evidence=dict(text=dict(seq=1, ms=90)))
    step(2, "File", submit=1, old=[prior])
    assert not taught


def test_unteachable_clip_cannot_be_cleared_by_an_early_receipt():
    step, taught, _, binding = _delivery()
    accept = binding.bank.teach
    binding.bank.teach = lambda i, label: False if i == 41 else accept(i, label)
    step(1, "File", ended=[41])
    step(2, "File", submit=1)
    step(3, "Copy", ended=[57])
    step(4, "Copy", submit=3)
    assert not taught


@pytest.mark.parametrize("split", [False, True])
def test_read_submits_only_live_text_as_a_side_channel(split):
    if __package__:
        from .agent import Controller
    else:
        from agent import Controller

    stream = _stream()
    image, controls, report = _feedback_surface("File")
    stream.feed(image, 0)
    sample = stream.sample(image)
    packet = stream.feed(image, 90)
    rows = [report, dict(controls[0], confidence=0.25)]
    requests = []
    proofs = []
    controller = SimpleNamespace(
        stream=stream,
        readers={"text": None},
        jobs={"text": (SimpleNamespace(done=lambda: True, result=lambda: rows), sample)},
        signal_actions=SimpleNamespace(submit_text=lambda *args: requests.append(args)),
        label_proof=SimpleNamespace(submit=lambda *args: proofs.append(args)) if split else None,
        slots=None,
        fields=None,
        edits=None,
        log=lambda **_: None,
        deadlines={"text": 500},
    )
    Controller._read(controller, image, packet)
    assert controller.direct_form is None
    ((observed, source, accepted, raw),) = requests
    assert observed is packet and source is sample and raw is rows
    assert [row["text"] for row in accepted] == [report["text"]] and not observed["objects"]
    if split:
        ((source, labels, original),) = proofs
        assert source is sample and original is rows and labels == accepted
    else:
        assert not proofs


@pytest.mark.parametrize("visible", [True, False])
def test_old_feedback_or_a_lost_feedback_patch_cannot_be_rebound_on_delivery(visible):
    step, taught, _, _ = _delivery()
    step(1, "File" if visible else None)
    step(2, "File", ended=[41])
    step(3, "File" if visible else None)
    step(4, "File", submit=2)
    step(5, "File")
    assert not taught


@pytest.mark.parametrize("fault", ["early", "late", "gone", "simultaneous", "issued", "reset", "rival", "wrong_tick"])
def test_first_report_still_requires_fresh_unique_ownership(fault):
    step, taught, _, binding = _delivery()
    if fault == "issued":
        binding.issued.add(41)
    if fault == "early":
        step(1, "File")
        step(2, "File", ended=[41], submit=1)
    elif fault == "late":
        step(1, "File", ended=[41])
        for i in range(2, 19):
            step(i, "File")
        step(19, "File", submit=1)
    else:
        step(1, "File", ended=[41, 57] if fault == "simultaneous" else [41])
        rival = [_feedback_surface("Copy")[2]] if fault == "rival" else []
        step(
            2,
            None if fault == "gone" else "File",
            submit=1,
            more=rival,
            reset=fault == "reset",
            observe=fault != "wrong_tick",
        )
        if fault == "wrong_tick":
            step(3)
    assert not taught


def _adjacent_reports(fault=None):
    """A delayed reading of one ended cue arrives while the next result is visible."""
    stream = _stream()
    binding = _observer()
    records, taught, samples = [], [], {}
    binding.log = lambda **row: records.append(row)

    def teach(ident, name):
        if ident == 12 and fault == "untracked":
            return False
        taught.append((ident, name))
        return True

    binding.bank.teach = teach
    last = 9 if fault == "expired" else 7
    for seq in range(last + 1):
        if seq == 4 and fault == "issued":
            binding.issued.add(23)
        name = None if not seq else "File" if seq < 4 else "Copy"
        if (seq == 3 and fault == "lost") or (seq == 5 and fault == "blink"):
            name = None
        if seq >= 4 and fault == "repeated":
            name = "File"
        if seq == 0 and fault == "old":
            name = "File"
        image, controls, report = _feedback_surface(name)
        packet = stream.feed(image, seq * (200 if fault == "expired" else 90))
        stamp = dict(seq=seq, ms=packet["ms"])
        if fault == "legend" and seq == 3:
            controls = controls[:-1]
        packet["objects"].extend(dict(control, evidence=dict(text=stamp)) for control in controls)
        if seq == 3 and fault == "reset":
            packet["reset"] = "time_gap"
        samples[seq] = stream.sample(image), report
        if seq in (4, last):
            source = 2 if seq == 4 else seq - 2
            sample, row = samples[source]
            if fault == "tamper" and seq == 4:
                sample = SimpleNamespace(
                    stream=sample.stream, epoch=sample.epoch, ms=sample.ms, seq=source, image=255 - sample.image
                )
            if (fault == "weak" and seq == 4) or (fault == "second_weak" and seq == last):
                row = dict(row, confidence=0.45)
            if fault == "unrelated" and seq == last:
                row = dict(row, text="Ignore: Copy")
            raw = [controls[0], row]
            if seq == 4 and fault == "rival":
                raw.append(_feedback_surface("Index")[2])
            if seq == last and fault == "second_rival":
                raw.append(_feedback_surface("Index")[2])
            # The first caption is gone by the time OCR returns. The second
            # has an independent, live receipt for this same display region.
            accepted = [dict(controls[0], evidence=dict(text=dict(seq=source, ms=sample.ms)))]
            if seq == last and fault != "missing":
                since = seq if fault == "reassigned" else source
                accepted.append(dict(row, id=101, since=since, evidence=dict(text=dict(seq=source, ms=sample.ms))))
            binding.submit_text(packet, sample, accepted, raw)
        ended = {1: [12], 4: [23]}.get(seq, [])
        if seq == 4 and fault == "simultaneous":
            ended = [23, 34]
        events = [dict(id=k, phase="trigger", event="disappeared", reason="missing") for k in ended]
        binding.signals.update = lambda *_, batch=events: batch
        assert not binding.observe(image, packet)
        if seq < last:
            assert not taught
    return taught, [row for row in records if row["event"] == "event_example"]


def test_only_paired_independent_status_changes_can_recover_two_ended_examples():
    taught, receipts = _adjacent_reports()
    assert taught == [(12, "file"), (23, "copy")]
    assert [(r["end_seq"], r["report_seq"], r["seq"]) for r in receipts] == [(1, 2, 7), (4, 5, 7)]
    assert all(r["paired_history"] for r in receipts)


@pytest.mark.parametrize("fault", [
    "lost", "blink", "old", "repeated", "rival", "second_rival", "missing", "weak", "second_weak",
    "issued", "untracked", "simultaneous", "legend", "tamper", "reset", "unrelated", "expired", "reassigned",
])
def test_delayed_history_must_not_resolve_ambiguous_or_expired_pairs(fault):
    taught, receipts = _adjacent_reports(fault)
    # A reset may allow the later independent live receipt, never the old one.
    assert not any(r.get("paired_history") for r in receipts)
    assert not taught or fault == "reset" and taught == [(23, "copy")]
