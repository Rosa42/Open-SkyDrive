from threading import Event, Lock

from adaptive.broker import InferenceBroker, Request


def test_serial_priority_and_fifo():
    entered, release = Event(), Event()
    order = []
    overlaps = []
    active = set()
    lock = Lock()

    def backend(request, timeout):
        name = request.context["id"]
        with lock:
            order.append(name)
            active.add(name)
            overlaps.append(len(active))
        try:
            if name == "first":
                entered.set()
                assert release.wait(3)
            return "{}"
        finally:
            with lock:
                active.remove(name)

    with InferenceBroker(backend) as broker:
        def submit(role, name):
            return broker.submit(Request(role, {"id": name}, {}), timeout=3)

        first = submit("planner", "first")
        assert entered.wait(2)
        jobs = [submit("planner", "queued"), submit("executor", "short"),
                submit("executor", "second-short")]
        assert order == ["first"]
        release.set()
        assert all(job.result(2).status == "ok" for job in [first, *jobs])
        assert order == ["first", "short", "second-short", "queued"]
        assert max(overlaps) == 1
        assert all(job.result().queue_ms >= 0 and job.result().inference_ms >= 0 for job in jobs)


def test_inflight_cancel_and_queue_expiry_keep_slot_occupied():
    entered, release = Event(), Event()
    order = []

    def backend(request, timeout):
        order.append(request.role)
        entered.set()
        assert release.wait(3)
        return "{}"

    with InferenceBroker(backend) as broker:
        first = broker.submit(Request("planner", {}, {}))
        assert entered.wait(2)
        expired = broker.submit(Request("executor", {}, {}), timeout=0.02)
        first.cancel()
        assert not expired.done()
        assert not Event().wait(0.04)
        release.set()
        assert first.result(2).status == "cancelled"
        assert expired.result(2).status == "timeout"
        assert order == ["planner"]
