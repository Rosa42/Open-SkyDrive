"""Trusted runtime records and strict JSON contracts for the two model roles."""

from dataclasses import dataclass
from typing import Annotated, Literal

from pydantic import BaseModel, ConfigDict, Field, StringConstraints, field_validator

Id = Annotated[str, StringConstraints(min_length=1, max_length=96)]
Text = Annotated[str, StringConstraints(min_length=1, max_length=256)]
Choice = Literal["ACT", "WAIT", "OBSERVE", "DEFER", "ASK_USER", "STOP_PROPOSAL"]


class Contract(BaseModel):
    model_config = ConfigDict(strict=True, extra="forbid", frozen=True, revalidate_instances="always")


class GoalSpec(Contract):
    target: Id
    outcome: Id
    intent: Text = "Complete the registered fixture outcome"
    allowed: tuple[Id, ...] = Field(max_length=32)
    forbidden: tuple[Id, ...] = Field(default=(), max_length=32)
    controls: tuple[Id, ...] = Field(default=(), max_length=16)
    text_slots: dict[Id, Text] = Field(default_factory=dict, max_length=16)

    @field_validator("text_slots")
    @classmethod
    def printable_text(cls, slots):
        if any(not text.isprintable() for text in slots.values()):
            raise ValueError("text slots require printable characters")
        return slots


class StepSpec(Contract):
    capability_id: Id
    verifier_id: Id


@dataclass(frozen=True)
class Checkpoint:
    id: str
    action_id: str
    step: StepSpec


@dataclass(frozen=True)
class Plan:
    checkpoints: tuple[Checkpoint, ...] = ()


class Guidance(Contract):
    kind: Literal["INSERT_BEFORE", "REPLACE_SUFFIX"]
    anchor: Id
    steps: tuple[StepSpec, ...] = Field(max_length=8)


@dataclass(frozen=True)
class Version:
    goal_revision: int
    plan_revision: int
    event_sequence: int


@dataclass(frozen=True)
class Option:
    decision: Choice | Literal["CALL"]
    id: str


class Decision(Contract):
    decision: Choice
    option_id: Id


class ToolCall(Contract):
    decision: Literal["CALL"]
    tool: Id
    arguments: dict


class TargetArgs(Contract):
    epoch: Id
    seq: Annotated[int, Field(ge=1)]
    control: Id


class PointArgs(TargetArgs):
    x: Annotated[int, Field(ge=0, le=32767)]
    y: Annotated[int, Field(ge=0, le=32767)]


class TypeArgs(TargetArgs):
    text_slot: Id


class KeyArgs(TargetArgs):
    key: Literal["tab", "escape", "backspace", "enter"]


class MacroArgs(PointArgs):
    text_slot: Id


@dataclass(frozen=True)
class Tool:
    parameters: type[TargetArgs]
    operations: tuple[str, ...]


TOOLS = {
    "ui.move": Tool(PointArgs, ("ui.move",)),
    "ui.click": Tool(PointArgs, ("ui.click",)),
    "ui.double_click": Tool(PointArgs, ("ui.double_click",)),
    "ui.right_click": Tool(PointArgs, ("ui.right_click",)),
    "ui.type": Tool(TypeArgs, ("ui.type",)),
    "ui.key": Tool(KeyArgs, ("ui.key",)),
    "ui.invoke": Tool(TargetArgs, ("ui.invoke",)),
    "ui.move_click_type": Tool(MacroArgs, ("ui.move", "ui.click", "ui.type")),
}


class ActionReceipt(Contract):
    action_id: Id
    status: Literal["ack", "failed", "unknown"]


@dataclass(frozen=True)
class Event:
    kind: Literal["goal", "guide", "observe", "receipt", "accept", "stop"]
    payload: object = None
    version: Version | None = None
