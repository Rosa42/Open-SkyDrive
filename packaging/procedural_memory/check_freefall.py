"""Offline bridge smoke test. Run with the target Freefall src on PYTHONPATH.

Only synthetic client events reach an in-process Session. Readiness means a
frame is available to inspect. It never grants recording or execution rights.
"""

import asyncio
from contextlib import redirect_stdout
import json
from io import BytesIO, StringIO
from pathlib import Path
from tempfile import TemporaryDirectory

from PIL import Image

from freefall.config import Config
from freefall.server.session import HEADER, Session
from check_core import EFFECT, fixture
from skydive_pm.__main__ import main as manage
from skydive_pm.freefall_bridge import guard_advice, session_ready, suggest
from skydive_pm.private import protect, recheck


class MemoryClient:
    """Observe outgoing message types without a socket or an input backend."""

    def __init__(self):
        self.events = []

    async def send(self, message):
        self.events.append(json.loads(message)["type"])


def check(condition, detail):
    if not condition:
        raise AssertionError(detail)


async def probe(mode, jpeg, advisor, facts, *, platform="windows", capture="app", target="FixtureApp", eligible=True):
    client = MemoryClient()
    config = Config(provider="fake:demo", decider="fake", stt="fake:search", log_sessions=False, app_notes=False)
    session = Session(config, client)
    label = f"{platform}/{mode}/{capture}/{target}"

    async def report(seq, **changes):
        data = dict(held=[], pointer={"x": 0, "y": 0}, **changes)
        event = dict(type="client.state", id=f"evt_{seq}", session=session.id, ts=seq / 10, data=data)
        await session.receive(json.dumps(event))

    try:
        check(session.mode == "dry-run", "Freefall default mode changed")
        # The wire schema requires an explicit mode, even for the default.
        await session.create(dict(mode=mode, modes=[mode], platform=platform, capture=capture, target_app=target))
        check("session.created" in client.events and session.mode == mode, f"{label}: handshake failed")
        check(session_ready(session) is False, f"{label}: accepted a missing frame")
        await session.receive(HEADER.pack(1, 0.1, 1) + jpeg)
        check(session_ready(session) is eligible, f"{label}: wrong observation scope")
        check(suggest(session, advisor, EFFECT, facts).reason == "disabled", "adapter must default off")

        def advise():
            return suggest(session, advisor, EFFECT, facts, enabled=True).kind

        check(advise() == ("PROPOSE" if eligible else "STOP"), "wrong advice state")
        check(guard_advice(session, advisor, EFFECT, facts).reason == "disabled", "guard query must default off")
        constraints = guard_advice(session, advisor, EFFECT, facts, enabled=True)
        check(constraints.reason == ("no_guard" if eligible else "session_unavailable"), "guard scope drift")
        if eligible:
            await report(2, frames_held="Synthetic pause")
            check(advise() == "STOP", "held context leaked")
            check(session_ready(session) is False, f"{label}: accepted a held frame")
            await report(3)
            check(session.frames_held is None, f"{label}: hold was not cleared")
            check(session_ready(session) is False, f"{label}: reused the pre-pause frame")
            # Identical pixels, new capture. Recovery depends on frame generation.
            await session.receive(HEADER.pack(1, 0.4, 2) + jpeg)
            check(session_ready(session) is True, f"{label}: rejected fresh frame")
            check(advise() == "PROPOSE", "missing advice on resumed frame")
            await session.stop()
            check(advise() == "STOP", "reused the pre-stop frame")
    finally:
        await session.close()
        check(not session_ready(session), "accepted a closed session")
        check("computer.commands" not in client.events, f"{label}: emitted commands")


async def main():
    buf = BytesIO()
    Image.new("RGB", (128, 96), "white").save(buf, "JPEG")
    jpeg = buf.getvalue()
    with TemporaryDirectory() as tmp:
        root = Path(tmp) / "isolated"
        with redirect_stdout(StringIO()) as output:
            check(manage(["--directory", str(root), "learn"]) == 0, "private library setup failed")
        check(json.loads(output.getvalue())["candidates"] == 0, "expected an empty library")
        token = protect(root, required=("catalog.sqlite", "reviews.sqlite"))
        _, _, _, advisor, facts = fixture(root)
        recheck(root, token)
        await probe("dry-run", jpeg, advisor, facts)
        await probe("guide", jpeg, advisor, facts)
        await probe("dry-run", jpeg, advisor, facts, platform="linux", eligible=False)
        await probe("dry-run", jpeg, advisor, facts, capture="screen", eligible=False)
        await probe("dry-run", jpeg, advisor, facts, target=None, eligible=False)
        recheck(root, token)
        check(not (root / "effects.sqlite").exists(), "unexpected effects database")
    print("PASS: private library, Freefall scope, dry-run, guide, hold, resume, stop and close. No commands emitted.")


if __name__ == "__main__":
    asyncio.run(main())
