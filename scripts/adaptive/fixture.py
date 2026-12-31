"""In-memory app with an explicit receipt channel and independent state readback."""

from dataclasses import asdict, dataclass, field, replace
from time import monotonic

from .contracts import ActionReceipt, TOOLS

DETERMINISTIC = {"prepare": "prepared", "mark": "marked", "finish": "finished"}
CAPABILITIES = dict.fromkeys((*DETERMINISTIC, *TOOLS), "readback")
OUTCOMES = {*DETERMINISTIC.values(), "typed", "moved", "clicked", "invoked", "keyed"}


@dataclass(frozen=True)
class Control:
    id: str
    bounds: tuple[int, int, int, int]
    patch: str
    enabled: bool = True
    password: bool = False


@dataclass(frozen=True)
class Observation:
    epoch: str = "fixture-epoch"
    seq: int = 1
    hwnd: int = 1
    pid: int = 42
    instance: int = 1
    rect: tuple[int, int, int, int] = (0, 0, 100, 100)
    foreground: bool = True
    controls: tuple[Control, ...] = (
        Control("editor", (10, 10, 75, 32), "editor-v1"),
        Control("password", (10, 40, 75, 60), "password-v1", password=True),
    )
    taken: float = field(default_factory=monotonic)


@dataclass(frozen=True)
class Operation:
    action_id: str
    operation: str
    control: str = ""
    point: tuple[int, int] | None = None
    text: str | None = field(default=None, repr=False)
    key: str | None = None


def contains(rect, point):
    left, top, right, bottom = rect
    x, y = point
    return left <= x < right and top <= y < bottom


class FixtureAdapter:
    """Trusted experiment boundary. Calls are bounded and run on the Runtime owner thread."""

    target = "fixture"
    capabilities = CAPABILITIES
    deterministic = frozenset(DETERMINISTIC)
    outcomes = OUTCOMES
    block_on_refusal = False

    def accepts_goal(self, goal):
        return True

    def accepts_plan(self, names):
        return True

    def final_readback(self, goal):
        """Optional terminal check on receipt. Simulated outcomes remain dynamic."""
        return None

    def model_observation(self, snapshot):
        return asdict(snapshot)

    def cancel(self):
        """Signal an asynchronous worker, if any. May be called from any thread."""

    def __init__(self):
        self.snapshot = Observation()
        self._identity = self._window(self.snapshot)
        self.sent: list[Operation] = []
        self.focus = "editor"
        self.facts: set[str] = set()
        self.pointer = None
        self.editor_text = ""
        self._pending = None
        self._effects: dict[str, Operation] = {}

    @staticmethod
    def _window(snapshot):
        return snapshot.hwnd, snapshot.pid, snapshot.instance

    def observe(self):
        return self.snapshot

    def ready(self, goal, checkpoint, *, snapshot):
        return True

    def change(self, **changes):
        self.snapshot = replace(self.snapshot, seq=self.snapshot.seq + 1, taken=monotonic(), **changes)
        return self.snapshot

    def permits(self, snapshot, goal, operation, *, require_focus=True):
        live = self.observe()
        if (goal.target != "fixture" or live != snapshot or self._window(live) != self._identity
                or not live.foreground or not 0 <= monotonic() - live.taken <= 30):
            return False
        if operation.operation in DETERMINISTIC:
            return True
        if operation.control not in goal.controls:
            return False
        controls = [control for control in live.controls if control.id == operation.control]
        if len(controls) != 1:
            return False
        control = controls[0]
        if not control.enabled or control.password or not control.patch:
            return False
        left, top, right, bottom = live.rect
        if not (right > left and bottom > top):
            return False
        window = (0, 0, right - left, bottom - top)
        if operation.point is not None:
            hits = [item.id for item in live.controls if contains(item.bounds, operation.point)]
            if not contains(window, operation.point) or hits != [control.id]:
                return False
        else:
            x0, y0, x1, y1 = control.bounds
            if not (x0 < x1 and y0 < y1 and contains(window, (x0, y0)) and contains(window, (x1 - 1, y1 - 1))):
                return False
        return (
            not require_focus or operation.operation not in {"ui.type", "ui.key"} or self.focus == control.id
        )

    def send(self, operation):
        if self._pending is not None:
            raise RuntimeError("fixture already has an outstanding operation")
        self.sent.append(operation)
        self._pending = operation

    def complete(self, action_id, *, status="ack", apply=True):
        receipt = ActionReceipt(action_id=action_id, status=status)
        operation = self._pending
        if operation is None or action_id != operation.action_id:
            raise ValueError("receipt does not match fixture operation")
        self._pending = None
        if apply and status != "failed":
            self._apply(operation)
        return receipt

    def _apply(self, operation):
        name = operation.operation
        if name in DETERMINISTIC:
            self.facts.add(DETERMINISTIC[name])
        elif name == "ui.move":
            self.pointer = operation.point
            self.facts.add("moved")
        elif name in {"ui.click", "ui.double_click", "ui.right_click"}:
            self.focus = operation.control
            self.facts.add("clicked")
        elif name == "ui.type":
            self.editor_text = operation.text
            self.facts.add("typed")
        elif name == "ui.key":
            self.facts.add("keyed")
        elif name == "ui.invoke":
            self.facts.add("invoked")
        self._effects[name] = operation

    def verify(self, verifier_id, operation):
        if (verifier_id != "readback" or self._window(self.observe()) != self._identity
                or self._effects.get(operation.operation) != operation):
            return False
        name = operation.operation
        if name in DETERMINISTIC:
            return DETERMINISTIC[name] in self.facts
        if name == "ui.type":
            return self.focus == operation.control and self.editor_text == operation.text
        if name == "ui.move":
            return self.pointer == operation.point
        if name in {"ui.click", "ui.double_click", "ui.right_click"}:
            return self.focus == operation.control
        return True

    def goal_met(self, goal):
        return goal.outcome in self.facts
