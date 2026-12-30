from types import SimpleNamespace
import pytest

if __package__:
    from .slot_history import Callouts
    from .test_symbol_memory import scene
else:
    from slot_history import Callouts
    from test_symbol_memory import scene


def frame(n, *, final=False, epoch=1, duplicate=False):
    image, boxes = (
        scene((51, 150, 32, "stem"), (313, 160, 32, "stem" if duplicate else "bar"))
        if final
        else scene((92, 92, 45, "bar"), (224, 85, 23, "stem"))
    )
    image[210:245, 23:82] = (240, 80, 90)
    image[210:245, 123:182] = (30, 218, 110)
    return SimpleNamespace(image=image, stream="visible", epoch=epoch, seq=n, ms=n * 500), boxes


def request(boxes, value="08:25"):
    return dict(
        kind="request",
        subject=boxes[0],
        time=value,
        tag=[23, 210, 82, 245],
        relation=dict(op="after", other=boxes[1], steps=None),
    )


def collect(log, n=7, **kwargs):
    sample, boxes = frame(n, final=True, **kwargs)
    grid = dict(member_status="observed", members=boxes)
    axes = dict(status="observed", tag_boxes=[[123, 210, 182, 245], [23, 210, 82, 245]])
    return log.bind(sample, grid, axes)


def test_reidentify_embedded_symbol_and_header_after_reorder():
    log = Callouts()
    for n in range(1, 5):
        sample, boxes = frame(n)
        row = request(boxes) if n < 3 else dict(kind="change", subject=boxes[0], time="09:10")
        assert log.add(sample, [row]) == 1
        sample.image[:] = 0
    facts = collect(log)
    assert facts["records"] == [
        dict(kind="request", uid=1, time="08:25", tag=1, relation=dict(op="after", other=0, steps=None)),
        dict(kind="change", uid=1, time="09:10"),
    ]


@pytest.mark.parametrize("case", ["same_frame", "duplicate", "conflict", "epoch", "age", "out_of_order", "capacity"])
def test_stale_or_uncertain_readings_cannot_issue_facts(case):
    log = Callouts(capacity=1 if case == "capacity" else 12)
    first, boxes = frame(1)
    log.add(first, [request(boxes)] * (2 if case == "same_frame" else 1))
    if case != "same_frame":
        second, other = frame(1 if case == "out_of_order" else 2)
        log.add(second, [request(other, "18:25" if case == "conflict" else "08:25")])
    result = collect(log, 300 if case == "age" else 7, duplicate=case == "duplicate", epoch=2 if case == "epoch" else 1)
    assert result["status"] != "observed" and not result["records"]
