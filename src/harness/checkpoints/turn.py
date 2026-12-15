"""The turn so far, as the host's predicate reads it, rebuilt from the session's events.

Nothing is kept between callbacks: the events of the run are the record, so a run that a
restart resumes in another process reads the same turn."""

from __future__ import annotations

from collections.abc import Mapping
from dataclasses import dataclass
from types import MappingProxyType
from typing import Any, Callable, Optional

from google.adk.agents.readonly_context import ReadonlyContext
from google.adk.events import Event
from google.adk.sessions.state import State
from google.genai import types

from ..replies.agent_note import NOTE_CALL


@dataclass(frozen=True)
class ToolStep:
    """One tool call the agent made this turn."""

    name: str
    args: Mapping[str, Any]


@dataclass(frozen=True)
class TurnSoFar:
    """The turn's tool calls in order (the one being handled included), the person's
    message that started it, and a read-only copy of the session's state."""

    steps: tuple[ToolStep, ...]
    message: Optional[types.Content]
    state: Mapping[str, Any]


IsHeavy = Callable[[TurnSoFar], bool]


def run_events(context: ReadonlyContext) -> list[Event]:
    """The session's events of this run."""
    return [
        event for event in context.session.events if event.invocation_id == context.invocation_id
    ]


def turn_so_far(context: ReadonlyContext) -> TurnSoFar:
    """The turn as the host's predicate sees it."""
    steps = tuple(
        ToolStep(part.function_call.name, dict(part.function_call.args or {}))
        for event in run_events(context)
        if event.author != "user" and event.content is not None
        for part in event.content.parts or []
        if part.function_call is not None
        and part.function_call.name
        and part.function_call.name != NOTE_CALL
    )
    raw = context.state
    state = MappingProxyType(raw.to_dict() if isinstance(raw, State) else dict(raw))
    return TurnSoFar(steps=steps, message=context.user_content, state=state)
