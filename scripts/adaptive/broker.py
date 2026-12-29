"""One worker owns the model slot. Cancellation never interrupts the backend."""

from concurrent.futures import Future
from dataclasses import dataclass, field
from itertools import count
import heapq
from http.client import HTTPException
import json
import math
from threading import Condition, Event, Lock, Thread
from time import monotonic
from typing import Literal


@dataclass(frozen=True)
class Request:
    role: Literal["planner", "executor"]
    context: dict
    schema: dict
    prompt: str = ""


@dataclass(frozen=True)
class Reply:
    status: str
    content: str | None
    queue_ms: float
    inference_ms: float
    error: str = ""


@dataclass
class Job:
    deadline: float
    submitted: float
    _reply: Future = field(default_factory=Future)
    _cancelled: Event = field(default_factory=Event)

    def cancel(self):
        self._cancelled.set()

    def done(self):
        return self._reply.done()

    def result(self, timeout=None):
        return self._reply.result(timeout)


class InferenceBroker:
    def __init__(self, backend=None):
        self._backend = backend if backend is not None else LocalQwen()
        self._pending = []
        self._sequence = count()
        self._condition = Condition()
        self._closed = False
        self._active = None
        self._worker = Thread(target=self._run, name="adaptive-inference", daemon=True)
        self._worker.start()

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        self.close()

    def submit(self, request, timeout=30):
        if request.role not in {"planner", "executor"} or not math.isfinite(timeout) or timeout <= 0:
            raise ValueError("invalid inference role or timeout")
        with self._condition:
            if self._closed:
                raise RuntimeError("inference broker closed")
            now = monotonic()
            job = Job(now + timeout, now)
            heapq.heappush(self._pending, (request.role == "planner", next(self._sequence), job, request))
            self._condition.notify()
            return job

    def close(self):
        with self._condition:
            self._closed = True
            for _, _, job, _ in self._pending:
                job.cancel()
                job._reply.set_result(Reply("cancelled", None, (monotonic() - job.submitted) * 1000, 0))
            self._pending.clear()
            if self._active is not None:
                self._active.cancel()
            self._condition.notify()

    def _run(self):
        while True:
            with self._condition:
                self._condition.wait_for(lambda: self._closed or self._pending)
                if self._closed:
                    return
                _, _, job, request = heapq.heappop(self._pending)
                self._active = job
            start = monotonic()
            status, content, error = "ok", None, ""
            elapsed = 0.0
            if not job._cancelled.is_set() and start < job.deadline:
                try:
                    content = self._backend(request, job.deadline - start)
                    if not isinstance(content, str):
                        raise ValueError("expected JSON text")
                except Exception as exc:
                    status, error = "error", type(exc).__name__
                elapsed = (monotonic() - start) * 1000
            with self._condition:
                if job._cancelled.is_set():
                    status = "cancelled"
                elif monotonic() >= job.deadline or error == "TimeoutError":
                    status = "timeout"
                job._reply.set_result(Reply(status, content if status == "ok" else None,
                                            (start - job.submitted) * 1000, elapsed, error))
                self._active = None


class LocalQwen:
    # Separate experiment brokers in this process still share one local transport.
    _slot = Lock()
    _uncertain = False

    def __call__(self, request, timeout):
        import local_llama

        deadline = monotonic() + timeout
        with LocalQwen._slot:
            if LocalQwen._uncertain:
                raise RuntimeError("previous local inference transport failed")
            remaining = deadline - monotonic()
            if remaining <= 0:
                raise TimeoutError
            body = {
                "model": local_llama.ALIAS,
                "messages": [
                    {"role": "system", "content": request.prompt},
                    {"role": "user", "content": json.dumps(request.context, ensure_ascii=False)},
                ],
                "temperature": 0,
                "max_tokens": 384 if request.role == "planner" else 160,
                "chat_template_kwargs": {"enable_thinking": False},
                "response_format": {"type": "json_schema", "json_schema": {
                    "name": request.role, "schema": request.schema, "strict": True,
                }},
            }
            try:
                response = local_llama.request("/v1/chat/completions", body, timeout=remaining)
            except (HTTPException, OSError, ValueError):
                # The server may still hold the slot after transport loss.
                LocalQwen._uncertain = True
                raise
            choice = response["choices"][0]
            if choice.get("finish_reason") == "length":
                raise ValueError("incomplete local reply")
            return choice["message"]["content"]
