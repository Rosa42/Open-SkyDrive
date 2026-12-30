from types import SimpleNamespace
from unittest.mock import patch

import cv2 as cv
import numpy as np
import pytest

if __package__:
    from . import analogy, agent
else:
    import analogy
    import agent


def test_inactive_comparison_reprobes_on_scene_change_deadline_or_other_proposal():
    match = analogy.Analogies({"drag": "match"}, lambda **k: None)
    screen = np.zeros((240, 320, 3), np.uint8)
    empty = dict(matches=[], ambiguous=[], dropped=0)
    assert match.due(screen, 100)
    match.observe(screen, frame(1), empty)
    assert not match.due(screen, 200)
    assert match.due(screen, 900)
    assert match.due(screen[:200], 200)
    assert match.due(np.full_like(screen, 110), 200)
    match.wake()
    assert match.due(screen, 210)
    source = dict(source=[1, 1, 5, 5], destination=[20, 20, 30, 30], score=0.99, reason="reciprocal")
    match.observe(screen, frame(3), dict(empty, matches=[source]))
    assert match.due(screen, 400)


def test_only_positive_matching_operations_are_authorized():
    assert analogy.extract(
        "Drag a token into its matching silhouette. Tap the tiles to cycle and match the example."
    ) == {"drag": "Drag a token into its matching silhouette", "click": "Tap the tiles to cycle and match the example"}
    for phrase in [
        "Do not drag to a match.",
        "Drag to a new panel.",
        "Tap to cycle until a sample arrives.",
        "If asked, drag each to a matching slot.",
        "Drag to a match only when allowed.",
    ]:
        assert not analogy.extract(phrase)


def frame(n, epoch=1):
    return dict(
        epoch=epoch, seq=n, ms=n * 100, phase="quiet", expires_ms=n * 100 + 150, objects=[], recent=[], reset=None
    )


def _panel(mode, *, background=23, retain=False):
    image = np.full((260, 420, 3), background, np.uint8)
    rows = []
    refs = []
    pairs = dict(matches=[], ambiguous=[], dropped=0)
    for i, x in enumerate((40, 170, 300)):
        if mode == "click" or retain:
            cv.circle(image, (x, 40), 16, (192, 137, 102), -1)
            cv.circle(image, (x, 110), 24, (86, 178, 231), -1)
        if mode == "click":
            refs.append(dict(box=[x - 17, 23, x + 17, 57]))
            rows.append(
                dict(
                    box=[x - 25, 85, x + 25, 135],
                    point=[x, 110],
                    reference_bgr=[192, 137, 102],
                    bgr=[86, 178, 231],
                    status="mismatch" if i == 0 else "match",
                    confidence=0.9,
                    stable_frames=3,
                )
            )
        if mode == "drag" or (retain and mode == "click"):
            a, b = [x - 20, 172, x + 20, 221], [x + 44, 172, x + 84, 221]
            for l, t, r, h in (a, b):
                cv.rectangle(image, (l + 8, t + 8), (r - 8, h - 8), (132, 167, 251), -1)
            if mode == "drag" and i == 0:
                pairs["matches"].append(dict(source=a, destination=b, score=0.99, reason="reciprocal"))
    report = dict(comparisons=rows, status="observed" if rows else "unknown", reset=None, reference=dict(members=refs))
    return image, pairs, report


def _step(observer, n, mode, *, cause=None, epoch=1, **options):
    image, pairs, report = _panel(mode, **options)
    state = frame(n, epoch)
    if cause == "reset":
        state["reset"] = "time_gap"
    elif cause == "dim":
        image = image // 6
    elif cause == "stale":
        report["ms"] = state["ms"] - 100
    elif cause == "ambiguous":
        pairs["ambiguous"] = [{}]
    elif cause == "unknown" and report["comparisons"]:
        report["comparisons"][-1]["status"] = "unknown"
    report.setdefault("ms", state["ms"])
    return observer.observe(image, state, pairs, report)


@pytest.mark.parametrize("mode,other", [("click", "drag"), ("drag", "click")])
def test_verified_replacement_allows_repeated_site_in_a_new_surface_only(mode, other):
    log = []
    a = analogy.Analogies(dict(click="compare", drag="match"), lambda **kw: log.append(kw))
    assert not _step(a, 1, mode)
    offer = _step(a, 2, mode)
    a.receipt(offer)
    assert not _step(a, 3, mode)
    _step(a, 4, other)
    second = _step(a, 5, other)
    assert second and second["op"] == other
    a.receipt(second)
    assert not _step(a, 6, other)
    assert not _step(a, 7, mode)
    a.receipt(offer)  # a delayed receipt from the earlier surface
    third = _step(a, 8, mode)
    assert third and third["signature"] == offer["signature"]
    assert [item["generation"] for item in (offer, second, third)] == [0, 1, 2]
    a.receipt(third)
    assert not _step(a, 9, mode)
    assert a.generation == 2
    events = [r for r in log if r["event"] == "comparison_surface"]
    assert [(r["seq"], r["generation"]) for r in events] == [(5, 1), (8, 2)]


@pytest.mark.parametrize(
    "cause", ["reset", "dim", "background", "missing", "transient", "retained", "stale", "ambiguous", "unknown"]
)
def test_non_evidence_never_releases_a_consumed_surface(cause):
    a = analogy.Analogies(dict(click="compare", drag="match"), lambda **kw: None)
    mode, other = ("drag", "click") if cause == "unknown" else ("click", "drag")
    _step(a, 1, mode)
    a.receipt(_step(a, 2, mode))
    for n in (3, 4, 5):
        midway = other
        if cause in ("missing", "dim", "reset") or (cause == "transient" and n != 4):
            midway = None
        if cause == "background":
            midway = mode
        _step(a, n, midway, cause=cause, background=54, retain=cause == "retained", epoch=2 if cause == "reset" else 1)
    for n in (6, 7, 8):
        assert not _step(a, n, mode, epoch=2 if cause == "reset" else 1)


@pytest.mark.parametrize("mode,cause", [("click", "dimmer"), ("click", "jitter"), ("drag", "jitter")])
def test_changed_exposure_or_slight_reboxing_alone_is_not_a_new_control(mode, cause):
    a = analogy.Analogies(dict(click="compare", drag="match"), lambda **kw: None)
    _step(a, 1, mode)
    a.receipt(_step(a, 2, mode))
    for n in (3, 4, 5):
        image, pairs, report = _panel(mode)
        if cause == "dimmer":
            image = image // 2
            for row in report["comparisons"]:
                for field in ("reference_bgr", "bgr"):
                    row[field] = [v // 2 for v in row[field]]
        else:
            for pair in pairs["matches"]:
                pair["source"][0] += 1
                pair["destination"][2] -= 1
            for row in report["comparisons"]:
                row["box"][2] += 1
        report["ms"] = n * 100
        assert not a.observe(image, frame(n), pairs, report)


def test_incomplete_comparison_reference_cannot_propose_or_clear_a_receipt():
    a = analogy.Analogies(dict(click="compare", drag="match"), lambda **kw: None)
    assert not _step(a, 1, "click", cause="unknown")
    assert not _step(a, 2, "click", cause="unknown")


def test_only_unambiguous_current_pair_can_be_consumed():
    a = analogy.Analogies({"drag": "move"}, lambda **k: None)
    pair = dict(source=[2, 3, 8, 9], destination=[10, 20, 24, 32], score=0.99, reason="reciprocal")
    rows = dict(matches=[pair], ambiguous=[], dropped=0)

    def observe(n, **kwargs):
        return a.observe(None, frame(n), dict(rows, **kwargs))

    assert not observe(1)
    assert not observe(2, ambiguous=[pair])
    assert not observe(3)
    match = observe(4)
    assert match["points"] == [[5, 6], [17, 26]]
    assert not observe(6)
    assert observe(7)
    a.receipt(match)
    assert not observe(8)
    assert not observe(9, matches=[])
    assert not observe(10)
    assert not observe(11)


def test_repeated_color_requires_measured_change_and_mismatch():
    a = analogy.Analogies({"click": "compare"}, lambda **k: None)

    def observe(n, bgr=(40, 50, 60), status="mismatch", stable_frames=2):
        row = dict(
            box=[1, 1, 11, 11],
            point=[6, 6],
            reference_bgr=[120, 120, 120],
            bgr=bgr,
            status=status,
            confidence=0.9,
            stable_frames=stable_frames,
        )
        report = dict(status="observed", reset=False, ms=n * 100, comparisons=[row])
        return a.observe(None, frame(n), None, report)

    assert not observe(1)
    item = observe(2)
    assert item["op"] == "click"
    a.receipt(item)
    assert not observe(3, (39, 54, 62))
    assert not observe(4, (120, 120, 120), "match")
    assert not observe(5, (120, 120, 110), "unknown")
    assert not observe(6, (230, 70, 60), stable_frames=1)
    assert observe(7, (230, 70, 60))
    assert not observe(8)


def test_unrelated_observer_does_not_steal_or_override_control():
    speech = SimpleNamespace(ready=True, sentences=[], update=lambda events: None)
    c = agent.Controller("Watch for changes.", None, None, speech)
    c.reference = object()
    c.contacts = SimpleNamespace(propose=lambda *args: dict(identity=(1, 1), value="a", box=[1, 2, 3, 4]), sent=set())
    c.stream = SimpleNamespace(feed=lambda *args: frame(1))

    def conflict(*args):
        c.proposed = dict(referent=1)
        return dict(op="click", source="relation")

    with patch.object(agent, "now", return_value=101):
        c._reference = lambda *args: None
        hit = c.tick(None, 100, [])
        assert hit["source"] == "contact"
        c.receipt(hit, sent=False)
        assert not c.contacts.sent
        c._reference = conflict
        assert not c.tick(None, 100, [])
        assert c.proposed is None
        c._reference = lambda *args: None
        c.contacts.propose = lambda *args: None
        assert not c.tick(None, 100, [])
    c.close()


def test_unmeasured_comparison_cannot_grant_an_uncontested_action():
    speech = SimpleNamespace(ready=True, sentences=[], update=lambda events: None)
    c = agent.Controller("Watch for changes.", None, None, speech)
    screen = np.zeros((240, 320, 3), np.uint8)
    empty = dict(matches=[], ambiguous=[], dropped=0)
    c.analogies = analogy.Analogies({"drag": "match"}, lambda **k: None)
    c.analogies.observe(screen, frame(1), empty)
    c.analogies.measure = lambda _: empty
    c.slots = SimpleNamespace(reading_grid=lambda image, ms: True)
    c.stream = SimpleNamespace(feed=lambda image, ms: frame(ms // 100))

    def slot(*args):
        c.proposed = dict(slot=1)
        return dict(op="click", source="allocation")

    c._slots = slot
    try:
        with patch.object(agent, "now", return_value=201):
            assert not c.tick(screen, 200, [])
            assert c.proposed is None
            assert c.tick(screen, 300, [])["source"] == "allocation"
    finally:
        c.close()


def test_slow_measurement_does_not_block_capture_queue_old_work_or_grant_control():
    from threading import Event

    slow, done = Event(), Event()
    calls, offers, reads = [], [], []
    speech = SimpleNamespace(ready=True, sentences=[], update=lambda events: None)
    c = agent.Controller("Observe the panel.", None, None, speech)
    c.analogies = analogy.Analogies({"drag": "match"}, lambda **k: None)
    c.slots = SimpleNamespace(reading_grid=lambda *args: False)
    c.stream = SimpleNamespace(feed=lambda image, ms: frame(ms // 100))
    screen = np.zeros((120, 180, 3), np.uint8)

    def measure(_):
        calls.append(1)
        if len(calls) == 1:
            assert slow.wait(2)
            return "expired"
        return "new"

    def slot(image, state):
        reads.append(state["seq"])
        c.proposed = dict(slot=1)
        return dict(op="click", source="allocation")

    def compare(image, state, pairs, report):
        offers.append((state["seq"], pairs))

    c.analogies.measure = measure
    c._slots, c._compare = slot, compare
    try:
        with patch.object(agent, "now", return_value=250):
            assert not c.tick(screen, 100, [])
            assert c.compare_sample["deferred"] == "deadline"
            assert c.proposed is None
            assert not c.tick(screen, 200, [])
            assert c.compare_sample["deferred"] == "busy"
            assert not offers and reads == [1, 2]
            c.late_comparison[0].add_done_callback(lambda _: done.set())
            slow.set()
            assert done.wait(2)
            assert not c.tick(screen, 300, [])
            assert c.tick(screen, 400, [])["source"] == "allocation"
            assert offers == [(3, "new"), (4, "new")]
            assert calls == [1, 1, 1]
    finally:
        slow.set()
        c.close()


def test_late_worker_failure_is_not_swallowed_even_on_close():
    from concurrent.futures import Future

    c = agent.Controller("Observe.", None, None, None)
    failed = Future()
    failed.set_exception(RuntimeError("detector failure"))
    c.late_comparison = (failed,)
    with pytest.raises(RuntimeError, match="detector failure"):
        c.close()


def test_discarding_a_late_palette_clears_stability_not_the_receipts():
    a = analogy.Analogies({"click": "compare"}, lambda **k: None)
    site = (10, 12, 20, 22)
    a.receipt(dict(op="click", signature=site, reference=(20, 30, 40), tone=(50, 60, 70)))
    old = a.stream
    a.previous.add((site, site))
    a._probe = object()
    a.last = (2, 3)
    a.interrupt()
    assert old is not a.stream and old.max_gap_ms == a.stream.max_gap_ms
    assert a.tones == {site: [((20, 30, 40), (50, 60, 70))]}
    assert not a.previous and a._probe is None and a.last is None

@pytest.mark.parametrize("case",["ready","pending","conflict","review","wait","expired","old_revision","no_item","new_onset","select"])
def test_ready_assignment_wakes_all_observers_without_reusing_a_conflict_check(case):
    from concurrent.futures import Future

    speech = SimpleNamespace(ready=case!="new_onset", revision=8, sentences=[], update=lambda events: None)
    c = agent.Controller("Observe both panels.", None, None, speech)
    screen = np.zeros((240, 320, 3), np.uint8)
    empty = dict(matches=[], ambiguous=[], dropped=0)
    c.analogies = analogy.Analogies({"drag": "match"}, lambda **k: None)
    c.analogies.observe(screen, frame(1), empty)
    sampled = []
    c.analogies.measure = lambda img: sampled.append(img is screen) or empty
    role = "select" if case=="select" else "assign"
    scope=(3,1,role,2,(1,0),(22,37,44,62))
    item=dict(scope=scope,role=role,partial=False,member=2,cell=scope[4],box=scope[5])
    c.slots = SimpleNamespace(reading_grid=lambda image, ms: True,
        observe=lambda *a,**k: None if case in ("no_item","old_revision","select") else item)
    c.stream = SimpleNamespace(feed=lambda image, ms: frame(ms // 100))
    def compare(*args):
        if case=="conflict":
            c.proposed = dict(comparison=1)
            return dict(op="click",source="comparison")
    c._compare=compare
    pending=Future()
    if case!="pending":
        pending.set_result(dict(review=case=="review",selection="wait" if case=="wait" else role))
    c.jobs["slot"]=pending, scope+(7 if case=="old_revision" else 8,False)
    try:
        with patch.object(agent,"now",return_value=352 if case=="expired" else 201):
            command=c.tick(screen,200,[])
            if case=="ready":
                assert command["source"]=="allocation" and command["member"]==2
                assert c.proposed["grant"]["selection"]=="assign"
            else:
                assert command is None and c.proposed is None
            expect=case not in ("pending","new_onset","old_revision","select")
            assert sampled==([True] if expect else [])
    finally:
        c.close()
