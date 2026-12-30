import json
from types import SimpleNamespace
from unittest.mock import patch

import pytest
import numpy as np

if __package__:
    from . import agent, slot_actions, slot_rules
    from .test_slot_dispatch import make, sample, state
    from .test_action_trace import decision, sample as receipts, verify, validate
else:
    import agent
    import slot_actions
    import slot_rules
    from test_slot_dispatch import make, sample, state
    from test_action_trace import decision, sample as receipts, verify, validate


ORDER = "Select a slot for each delivery, then ✓ when finished."
TEXT = ORDER + " Sort chronologically."


def test_local_clause_requires_positive_verbatim_authority():
    with patch.object(slot_actions, "_complete", return_value=json.dumps(dict(clause=ORDER))) as extract:
        assert slot_actions.extract("Move the pointer to a ruler.") is None
        assert slot_actions.extract("Never select a slot. Sort chronologically.") is None
        extract.assert_not_called()
        plan = slot_actions.extract(TEXT)
        assert plan["confirm"] and plan["clause"] == ORDER
        assert set(extract.call_args.args[0].schema["properties"]["clause"]["enum"]) == {ORDER[:-1], ""}
        assert not slot_actions.extract("Pick an empty position. Sort chronologically.")


@pytest.mark.parametrize(
    ("source", "quote"),
    [
        (ORDER, "Select a slot"),
        (ORDER, "Select a slot for each delivery"),
        ("Choose a slot only after approval.", "Choose a slot"),
        ("Only a reviewer may select a position.", "select a position"),
        ("An example follows: select a slot.", "select a slot."),
        ("Choose a slot, then ✓ after approval.", "Choose a slot, then ✓ after approval."),
        ("Select an empty position. Choose any slot.", "Select an empty position."),
    ],
)
def test_the_model_cannot_remove_conditions_or_borrow_another_commands_permission(source, quote):
    with patch.object(slot_actions, "_complete", return_value=json.dumps(dict(clause=quote))):
        assert slot_actions.extract(source + " Sort chronologically.") is None


@pytest.mark.parametrize(
    ("order", "confirm"),
    [
        ("Select a cell for each item", False),
        ("Choose a position in any lane, then ✓ when done", True),
        ("Select a cell for each item, then click ✔ once completed", True),
        ("Please choose an available space, then tap ✓ after finishing", True),
    ],
)
def test_completion_must_be_observable_from_the_placements(order, confirm):
    with patch.object(slot_actions, "_complete", return_value=json.dumps(dict(clause=order))):
        plan = slot_actions.extract("Tap Open once. 1. Sort chronologically.\n2. " + order + ".")
        assert plan["confirm"] is confirm


def test_unread_revision_invalidates_both_pending_and_active_plans():
    _, frame, grid, axes = make()
    slots = slot_actions.Slots(dict(slot_rules.extract(TEXT), clause=ORDER, confirm=True), lambda **kw: None)
    slots.session = object()
    slots.previous = "previous"
    slots.ingest(frame, dict(clauses=[], issues=["unresolved_revision"]))
    assert slots.previous is None and slots.session is None
    slots.ingest(sample(frame.image, 2), dict(grid=grid, axes=axes))
    assert slots.status == "unresolved_revision" and slots.session is None


def test_two_separate_grid_reads_after_recalled_observations_then_real_transport_check(monkeypatch):
    _, frame, grid, axes = make()
    seen = []

    def log(**kw):
        seen.append(kw)

    # Unlike the nearly identical office toolbar letters, these independently
    # textured tokens are visually distinct at the measured scale.
    rng = np.random.default_rng(421)
    for x, y, r, b in grid["members"]:
        frame.image[y:b, x:r] = rng.integers(0, 256, (b - y, r - x, 3), dtype=np.uint8)
    slots = slot_actions.Slots(dict(slot_rules.extract(TEXT), clause=ORDER, confirm=True), log)
    voice = SimpleNamespace(ready=True, sentences=[], revision=1)
    result = SimpleNamespace(route="zeroshot", confidence=0.85, choice="select", needs_review=False, latency_ms=1)
    ctrl = agent.Controller(TEXT, None, SimpleNamespace(choose=lambda *args: result), voice, log=log)
    ctrl.slots = slots
    monkeypatch.setattr(agent, "now", lambda: 660)
    ctrl.latest = dict(state(frame), phase="change", expires_ms=950)
    assert not ctrl._slots(frame.image, ctrl.latest)
    clauses = [
        dict(kind="request", subject=b, time=axes["times"][i // 2], tag=axes["tag_boxes"][i])
        for i, b in enumerate(grid["members"])
    ]
    for seq in [1, 2]:
        slots.ingest(sample(frame.image, seq), dict(clauses=clauses))
    reading = dict(grid=grid, axes=axes, mark=None)
    slots.ingest(sample(frame.image, 3), reading)
    assert not slots.session
    slots.ingest(sample(frame.image, 4), reading)
    assert slots.session, seen
    ctrl.latest = dict(state(sample(frame.image, 5)), phase="change", expires_ms=950)
    assert not ctrl._slots(frame.image, ctrl.latest)
    ctrl.jobs["slot"][0].result()
    voice.revision += 1
    assert not ctrl._slots(frame.image, ctrl.latest)
    ctrl.jobs["slot"][0].result()
    action = ctrl._slots(frame.image, ctrl.latest)
    assert action["speech_revision"] == voice.revision and not action["partial"]
    assert ctrl.proposed["grant"]["scope"][-2:] == (voice.revision, False)
    assert action["member"] == 0 and action["role"] == "select"
    validate(ctrl.proposed["grant"], action)
    assert not slots.session.pending
    ctrl.receipt(action, sent=False)
    assert not slots.session.pending
    action = ctrl._slots(frame.image, ctrl.latest)
    ctrl.receipt(action, sent=True)
    assert slots.session.pending
    ctrl.close()


def test_trace_rejects_swapped_cell_and_old_location():
    grant = decision("slot_choice", "assign", (11, 1, "assign", 2, [1, 0], [43, 50, 67, 70], 5, False))
    cmd = dict(op="click", source="allocation", role="assign", member=2, cell=[1, 0], version=11,
               points=[[55, 60]], speech_revision=5, partial=False)
    trace = receipts(grant, [cmd])
    assert verify(trace)["sent"]["first_use"] == 1
    for changes in (dict(member=1), dict(role="select"), dict(cell=[0, 1]), dict(version=10), dict(points=[[44, 60]])):
        with pytest.raises(ValueError):
            validate(grant, dict(cmd, **changes))
    trace[2]["epoch"] += 1
    with pytest.raises(ValueError, match="wrong_slot_epoch"):
        verify(trace)


def test_only_recent_visually_unchanged_grid_can_defer_a_competing_probe():
    _, frame, grid, axes = make()
    slots = slot_actions.Slots(dict(slot_rules.extract(TEXT), clause=ORDER), lambda **kw: None)
    assert not slots.reading_grid(frame.image, frame.ms + 50)
    slots.ingest(frame, dict(grid=grid, axes=axes))
    assert slots.reading_grid(frame.image, frame.ms + 400)
    assert not slots.reading_grid(frame.image, frame.ms + 1600)
    assert not slots.reading_grid(frame.image, frame.ms - 300)
    assert not slots.reading_grid(255 - frame.image, frame.ms + 30)
    assert not slots.reading_grid(frame.image[:80], frame.ms + 30)
    slots._clear()
    assert not slots.reading_grid(frame.image, frame.ms + 50)


def _remembered_schedule(colors=()):
    _, frame, grid, axes = make()
    rng = np.random.default_rng(947)
    for x, y, r, b in grid["members"]:
        frame.image[y:b, x:r] = rng.integers(0, 256, (b - y, r - x, 3), dtype=np.uint8)
    for (l, t, r, b), color in zip(axes["tag_boxes"], colors):
        frame.image[t:b, l:r] = color
    slots = slot_actions.Slots(dict(slot_rules.extract(TEXT), clause=ORDER, confirm=True), lambda **kw: None)
    calls = [
        dict(kind="request", subject=box, time=axes["times"][i // 2], tag=axes["tag_boxes"][i])
        for i, box in enumerate(grid["members"])
    ]
    for seq in (1, 2):
        slots.ingest(sample(frame.image, seq), dict(clauses=calls))
    slots.epoch = (frame.stream, frame.epoch)
    return slots, frame, dict(grid=grid, axes=axes, mark=None)


def _gap(slots, frame, fault=""):
    voice = SimpleNamespace(ready=True, discontinuities=0)
    before = dict(state(frame), seq=12, ms=1700, phase="quiet")
    image = frame.image.copy()
    if fault == "blank":
        image[:] = 0
    if fault == "earlier_audio":
        slots.observe(image, dict(before, seq=11, ms=1600), speech=voice)
        voice.discontinuities += 1
    slots.observe(image, before, speech=voice)
    next_state = dict(before, seq=13, ms=1975, epoch=before["epoch"] + 1, reset="time_gap", phase="baseline")
    if fault == "stream":
        next_state["stream"] = "other"
    elif fault == "layout":
        image[:] = image[::-1]
    elif fault == "shape":
        image = image[:-2]
    elif fault == "audio":
        voice.discontinuities += 1
    elif fault == "epoch":
        next_state["reset"] = "source"
    elif fault == "skip":
        next_state["seq"] += 3
    elif fault == "long":
        next_state["ms"] += 1500
    elif fault == "revision":
        slots.history.fault = "unresolved_revision"
    elif fault == "grid":
        slots.seen_grid = True
    assert not slots.observe(image, next_state, speech=voice)
    if fault == "late_audio":
        voice.discontinuities += 1
        slots.observe(image, dict(next_state, seq=14, ms=2060, reset=None, phase="quiet"), speech=voice)
    return next_state


def _fresh_grid(frame, seq, current):
    return SimpleNamespace(image=frame.image, stream=current["stream"], epoch=current["epoch"], seq=seq, ms=seq * 150)


def test_short_visual_pause_retains_only_candidates_and_needs_new_grid_evidence():
    slots, frame, reading = _remembered_schedule()
    version = slots.version
    current = _gap(slots, frame)
    assert slots.version > version and not slots.session and not slots.previous
    slots.ingest(_fresh_grid(frame, 15, current), reading)
    assert slots.previous and not slots.session
    slots.ingest(_fresh_grid(frame, 16, current), reading)
    assert slots.session and not slots.session.pending and not slots.session.done


@pytest.mark.parametrize(
    "fault",
    [
        "stream",
        "layout",
        "shape",
        "blank",
        "audio",
        "late_audio",
        "earlier_audio",
        "epoch",
        "skip",
        "long",
        "grid",
        "revision",
    ],
)
def test_no_actionable_evidence_survives_an_unverified_break(fault):
    slots, frame, reading = _remembered_schedule()
    current = _gap(slots, frame, fault)
    for seq in (15, 16):
        slots.ingest(_fresh_grid(frame, seq, current), reading)
    assert not slots.session and not slots.previous


def test_a_second_gap_cannot_seed_a_chain_of_reused_observations():
    slots, frame, reading = _remembered_schedule()
    latest = _gap(slots, frame)
    voice = SimpleNamespace(discontinuities=0, ready=True)
    slots.observe(frame.image, dict(latest, reset=None, seq=14, ms=2100, phase="quiet"), speech=voice)
    second = dict(latest, seq=15, epoch=latest["epoch"] + 1, ms=2370)
    slots.observe(frame.image, second, speech=voice)
    for seq in (17, 18):
        slots.ingest(_fresh_grid(frame, seq, second), reading)
    assert not slots.session and not slots.previous


@pytest.mark.parametrize("conflict", ["none", "member", "tag", "clock", "receipt", "later", "occupied", "expired"])
def test_header_change_before_input_requires_a_fresh_pair_and_reauthorization(conflict):
    from copy import deepcopy

    colors = [(140, 36, 92), (57, 160, 139), (105, 95, 230), (190, 140, 50), (70, 60, 30)]
    slots, frame, reading = _remembered_schedule(colors)
    axes = reading["axes"]
    for n in (3, 4):
        slots.ingest(sample(frame.image, n), reading)
    original = slots.session
    offer = original.offer(frame.image, state(sample(frame.image, 4)))
    assert offer
    if conflict == "receipt":
        original.receipt(offer, state(sample(frame.image, 4)))
    changed = frame.image.copy()
    for l, t, r, _ in axes["tag_boxes"]:
        changed[t : t + 3, l:r] //= 2
    fresh = deepcopy(reading)
    if conflict == "member":
        fresh["grid"]["members"].reverse()
    if conflict == "tag":
        for (l, t, r, b), color in zip(axes["tag_boxes"], reversed(colors)):
            changed[t:b, l:r] = color
    if conflict == "clock":
        fresh["axes"]["times"].reverse()
    if conflict == "occupied":
        fresh["grid"]["cells"][0]["occupancy"] = "occupied"
    step = 30 if conflict == "expired" else 6
    slots.ingest(sample(changed, step), fresh)
    assert not slots.session or not slots.session.offer(changed, state(sample(changed, step)))
    if conflict == "later":
        fresh["axes"]["times"].reverse()
    slots.ingest(sample(changed, step + 1), fresh)
    current = slots.session and slots.session.offer(changed, state(sample(changed, step + 1)))
    if conflict == "none":
        assert current and current["scope"][0] > offer["scope"][0]
        assert current["member"] == offer["member"] and current["cell"] == offer["cell"]
        assert slots.session is not original and not slots.session.pending
    else:
        assert not current
        for n in (step + 2, step + 3):
            slots.ingest(sample(frame.image, n), reading)
        assert not slots.session or not slots.session.offer(frame.image, state(sample(frame.image, step + 3)))


@pytest.mark.parametrize("fault", ["none", "pending", "new_version", "stale_history", "other_axes"])
def test_overlay_recheck_off_capture_thread_is_scoped_to_an_untouched_grid(fault, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy
    from threading import get_ident

    colors = [(140, 36, 92), (57, 160, 139), (105, 95, 230), (190, 140, 50), (70, 60, 30)]
    slots, frame, reading = _remembered_schedule(colors)
    for n in (3, 4):
        slots.ingest(sample(frame.image, n), reading)
    original = slots.session
    offer = original.offer(frame.image, state(sample(frame.image, 4)))
    changed = frame.image.copy()
    for l, t, r, _ in reading["axes"]["tag_boxes"]:
        changed[t : t + 3, l:r] //= 2
    caller = get_ident()
    checks, resolutions = [], []
    check = slot_actions.Placement.may_rebind
    resolve = slot_rules.resolve

    def checked(*args):
        checks.append(get_ident())
        return check(*args)

    def resolved(*args):
        resolutions.append(get_ident())
        return resolve(*args)

    monkeypatch.setattr(slot_actions.Placement, "may_rebind", checked)
    monkeypatch.setattr(slot_actions.slot_rules, "resolve", resolved)
    monkeypatch.setattr(slot_actions, "read", lambda *args: deepcopy(reading))
    clock = [dict(text=t) for t in reading["axes"]["times"]]
    with ThreadPoolExecutor(max_workers=1) as pool:

        def finish(n):
            slots.submit(sample(changed, n), clock, pool)
            slots.job[0].result(timeout=5)

        finish(6)
        assert checks and resolutions and caller not in checks + resolutions
        assert slots.session is original and original.reason is None
        if fault == "pending":
            original.receipt(offer, state(sample(frame.image, 4)))
        elif fault == "new_version":
            slots.version += 1
        elif fault == "stale_history":
            slots.history.latest = 5, 500
        assert slots.observe(changed, dict(state(sample(changed, 6)), phase="quiet")) is None
        if fault not in ("none", "other_axes"):
            assert not slots.rebinding
            return
        assert slots.rebinding and not slots.session
        if fault == "other_axes":
            reading = deepcopy(reading)
            reading["axes"]["times"].reverse()
        finish(8)
        current = slots.observe(changed, dict(state(sample(changed, 8)), phase="quiet"))
        assert caller not in checks + resolutions
        if fault == "none":
            assert current and current["scope"][0] > offer["scope"][0]
            assert len(checks) == len(resolutions) == 2
        else:
            assert not current and not slots.session and not slots.rebinding


@pytest.mark.parametrize("fault", ["none", "cleared", "older", "expired", "stream", "reset"])
def test_worker_resolves_on_private_history_and_cannot_resurrect_old_grid(fault, monkeypatch):
    from concurrent.futures import ThreadPoolExecutor
    from threading import get_ident

    slots, frame, reading = _remembered_schedule()
    original = slots.history
    source = original.latest
    caller = get_ident()
    resolved = []
    real = slot_rules.resolve

    def traced(*args):
        resolved.append(get_ident())
        return real(*args)

    monkeypatch.setattr(slot_rules, "resolve", traced)
    monkeypatch.setattr(slot_actions, "read", lambda *args: dict(reading))
    clock = [dict(text=t) for t in reading["axes"]["times"]]
    with ThreadPoolExecutor(max_workers=1) as pool:

        def compute(n):
            observation = sample(frame.image, n)
            slots.submit(observation, clock, pool)
            slots.job[0].result(timeout=5)
            return dict(state(observation), phase="quiet")

        view = compute(4)
        assert resolved and caller not in resolved
        assert original.latest == source and not slots.previous
        if fault == "cleared":
            slots._clear()
        elif fault == "older":
            slots.history.latest = 6, 600
        elif fault == "expired":
            view["ms"] += 1800
        elif fault == "stream":
            view["stream"] = "other"
        elif fault == "reset":
            view.update(epoch=3, reset="time_gap", phase="baseline")
        assert not slots.observe(frame.image, view)
        if fault != "none":
            assert slots.previous is None and not slots.session
            return
        assert slots.previous and not slots.session
        assert slots.history.latest == (4, 400)
        offer = slots.observe(frame.image, compute(6))
        assert offer and offer["role"] == "select"
        assert len(resolved) == 2 and caller not in resolved


@pytest.mark.parametrize("fault", [
    "none", "audio", "occupancy", "changed", "incomplete", "pending", "no_proof", "voice",
    "delayed_gap", "delayed_revision", "final_after_proof", "await_final",
])
def test_forced_only_after_agreeing_complete_views_without_a_full_solution(monkeypatch, fault):
    from concurrent.futures import ThreadPoolExecutor
    from copy import deepcopy
    from threading import get_ident

    slots, frame, reading = _remembered_schedule()
    recorded = []
    slots.log = lambda **kw: recorded.append(kw)
    snapshot = deepcopy(reading)
    rows = [
        dict(uid=i, kind="request", tag=i, **({"time": reading["axes"]["times"][0]} if i < 2 else {}))
        for i in range(len(reading["grid"]["members"]))
    ]
    if fault == "incomplete":
        rows.pop()
    if fault == "no_proof":
        for row in rows:
            row.pop("time", None)
    observed = []
    run = slot_rules.forced

    def check(*args):
        observed.append(get_ident())
        return run(*args)

    def bind(self, sample, grid, axes, *, audio=None):
        self.latest = sample.seq, sample.ms
        return dict(status="observed", records=deepcopy(rows))

    monkeypatch.setattr(slot_rules, "forced", check)
    monkeypatch.setattr(slot_actions, "read", lambda *args: deepcopy(snapshot))
    monkeypatch.setattr(slot_actions.Callouts, "bind", bind)
    clock = [dict(text=t) for t in reading["axes"]["times"]]
    speech = SimpleNamespace(ready=True, discontinuities=0, revision=2)

    with ThreadPoolExecutor(max_workers=1) as pool:

        def query(n):
            f = sample(frame.image, n)
            slots.submit(f, clock, pool, audio=speech.discontinuities, voice=speech.revision)
            slots.job[0].result(timeout=5)
            if n == 3 and fault == "delayed_gap":
                speech.discontinuities += 1
            if n == 3 and fault == "delayed_revision":
                speech.revision += 1
            return slots.observe(frame.image, dict(state(f), phase="quiet"), speech)

        assert not query(3)
        if fault == "changed":
            rows[0]["time"] = reading["axes"]["times"][1]
        if fault == "occupancy":
            snapshot["grid"]["cells"][-1]["occupancy"] = "occupied"
        if fault == "audio":
            speech.discontinuities += 1
        if fault == "voice":
            speech.revision += 1
        if fault == "await_final":
            speech.ready = False
        if fault == "pending":
            slots.ingest(sample(frame.image, 4), dict(issues=["revision"], clauses=[]))
        item = query(5)
        if fault not in ("none", "final_after_proof"):
            assert not item and not slots.session
            return
        assert len(observed) == 2 and get_ident() not in observed
        assert item and item["partial"] and item["member"] == 0 and item["cell"] == (0, 0)
        assert slots.session.partial and slots.session.solution == {0: (0, 0), 1: (0, 1)}
        proof = recorded[-1]["solution"]
        assert proof["assignment"] is None and proof["forced"] == slots.session.solution
        if fault == "final_after_proof":
            speech.revision += 1
        else:
            speech.discontinuities += 1
        assert not slots.observe(frame.image, dict(state(sample(frame.image, 7)), phase="quiet"), speech)
        assert slots.session is None


@pytest.mark.parametrize(
    "condition", ["clocks", "single", "older", "moved", "other_epoch", "late", "processed", "cleared"]
)
def test_in_flight_grid_probe_is_only_a_short_scheduling_hint(condition, monkeypatch):
    from concurrent.futures import Future

    slots, frame, reading = _remembered_schedule()
    current = sample(frame.image, 3)
    delayed = Future()
    if condition == "other_epoch":
        current.epoch += 1
    pool = SimpleNamespace(submit=lambda *args: delayed)
    rows = [dict(text=t) for t in reading["axes"]["times"]]
    slots.submit(current, rows[:1] if condition == "single" else rows, pool, audio=0)
    if condition == "cleared":
        slots._clear()
    if condition == "processed":
        delayed.set_result(dict(clauses=[]))
        assert not slots.observe(frame.image, dict(state(current), phase="quiet"))
    ms = current.ms + {"late": 1201, "older": -1}.get(condition, 640)
    pixels = 255 - frame.image if condition == "moved" else frame.image
    assert slots.reading_grid(pixels, ms) is (condition == "clocks")
    assert not slots.session and not slots.grid_view and not slots.seen_grid
    assert not slots.observe(frame.image, dict(state(current), phase="quiet"))


@pytest.mark.parametrize("ready", [True, False])
def test_delayed_ocr_cannot_relabel_capture_as_a_new_speech_revision(ready):
    captured = []
    speech = SimpleNamespace(revision=3, discontinuities=1, ready=ready)
    c = agent.Controller("Observe the schedule.", None, None, speech)
    c.readers["text"] = lambda image: []
    c.stream = SimpleNamespace(
        sample=lambda image: SimpleNamespace(image=image, stream="s", epoch=1, seq=1, ms=100),
        annotate=lambda *args, **kwargs: 0,
    )
    c.slots = SimpleNamespace(submit=lambda *args, **kwargs: captured.append(kwargs))
    try:
        state = dict(stream="s", epoch=1, ms=100, seq=1)
        c._read(None, state)
        c.jobs["text"][0].result(timeout=2)
        speech.revision, speech.discontinuities, speech.ready = 7, 2, True
        c._read(None, dict(state, ms=200, seq=2))
        assert captured == [dict(audio=1, voice=3 if ready else None)]
        assert c.slot_capture is None
    finally:
        c.close()
