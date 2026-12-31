"""One decision per condition. Real local Qwen, no desktop, simulated UI and worker."""

import argparse
from dataclasses import replace
import json
from pathlib import Path
from tempfile import TemporaryDirectory
from threading import Event
from unittest.mock import patch

import local_llama
from adaptive.broker import InferenceBroker
from adaptive.contracts import Event as Message
from adaptive.observation_memory import ObservationMemory
from adaptive.real_adapter import RealAdapter
from adaptive.runtime import Runtime
from screen_control import loop, windows, worker
from screen_control.core import Journal, Refused
from test_adaptive_real_adapter import Desktop, RUN, guide


class Panel(Desktop):
    """Feed both loops the same clock fault while leaving control identity unchanged."""

    def __init__(self, journal, condition):
        super().__init__()
        self.journal = journal
        self.condition = condition
        self.seq = 1

    def read(self, *args, **kwargs):
        snap = super().read(*args, **kwargs)
        if (self.condition == "persistent" or (self.condition == "recover" and self.seq == 2)
                or (self.condition == "late" and self.seq <= 3)):
            return replace(snap, uia_capture=(1, snap.frame.taken - 0.2))
        return snap


def require_online():
    if not local_llama.online():
        raise RuntimeError("This probe requires the already-running local Qwen service.")


def pill(panel, mode):
    facts = ObservationMemory("panel") if mode != "off" else None
    with (patch.object(loop, "dispatch", panel.dispatch),
          patch.object(loop.knowledge, "scope_of", return_value=""),
          patch.object(loop.knowledge, "recall", return_value=[]),
          patch.object(local_llama, "ensure_server", require_online),
          patch.object(loop, "choose", wraps=loop.choose) as choose):
        try:
            control = loop.Controller(panel.journal, Event(), facts=facts, require_direct=mode == "direct")
            control.run((RUN,), panel, panel.w, panel.epoch)
            result = "verified"
        except Refused:
            result = "refused"
        finally:
            if facts:
                facts.discard(close=True)
        return dict(selected=choose.call_count, result=result, facts=facts.stats if facts else {})


def adaptive(panel, mode):
    with (patch.object(windows, "check", panel.check), patch.object(windows, "hit", return_value=panel.child),
          patch.object(worker, "dispatch", panel.dispatch),
          RealAdapter(panel.w, panel, panel.journal, (RUN,), approved=True,
                      record_facts=mode == "shadow", require_direct=mode == "direct") as adapter,
          InferenceBroker() as broker, patch.object(broker, "submit", wraps=broker.submit) as submit):
        rt = Runtime(broker, adapter)
        rt.post(Message("goal", adapter.goal))
        rt.pump()
        # The same preapproved checkpoint in all arms. Only the executor uses Qwen.
        rt.post(Message("guide", guide(adapter), rt.version))
        job = rt.tick(timeout=60)
        reply = job.result(65)
        rt.pump()
        if reply.status != "ok":
            raise RuntimeError("executor unavailable")
        options = submit.call_args.args[0].context["options"]
        offered = any(o["decision"] == "ACT" for o in options)
        if rt.inflight_id:
            from test_adaptive_real_adapter import complete

            complete(rt, adapter)
        return dict(offered=offered, result=rt.status, decision=rt.last_decision,
                    ledger=list(rt.ledger.values()), facts=adapter.fact_stats)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--real-qwen", action="store_true", required=True)
    parser.parse_args()
    require_online()
    for path in (pill, adaptive):
        for condition in ("recover", "late", "persistent"):
            for mode in ("off", "shadow", "direct"):
                with TemporaryDirectory() as tmp:
                    panel = Panel(Journal(Path(tmp) / "journal.db"), condition)
                    result = path(panel, mode)
                    print(json.dumps(dict(path=path.__name__, condition=condition, mode=mode, **result,
                                          reads=len(panel.reads), sent=len(panel.calls),
                                          pending=bool(panel.journal.pending(panel.w)))), flush=True)


if __name__ == "__main__":
    main()
